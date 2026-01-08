from __future__ import print_function

import copy
import os
import sys
import time
import math
import torch.nn as nn
# import tensorboard_logger as tb_logger
import torch
import torch.backends.cudnn as cudnn

_FEDPPR_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _FEDPPR_ROOT not in sys.path:
    sys.path.insert(0, _FEDPPR_ROOT)

from utils.fedmobile_util import AverageMeter
from utils.fedmobile_util import accuracy
from utils.fedmobile_util import (
    fedmobile_set_loader as set_loader,
    fedmobile_set_model_classification as set_model,
    fedmobile_set_gen_model_classification as set_gen_model,
    fedmobile_gen_yr,
)
import torch.nn.functional as F
from models.FedMobileModel import MyMMModel
import numpy as np
# from communication import COMM
import random
import itertools
from kmeans_pytorch import kmeans, kmeans_predict
# torch.backends.cudnn.enabled=False
import psutil
import pynvml


#
# ------------------------------
# Config (use plain constants instead of argparse)
# ------------------------------
DISTILL = True
PROX = False
EVAL_GLOBAL_EACH_ROUND = True
EVAL_MISSING = None  # None -> follow DISTILL
EVAL_MISSING_MODE = "zero"  # "zero" or "pad"
EVAL_GEN_TEXT = True

GEN_LABEL_MODE_TRAIN = "true"  # "true" or "random"
GEN_LABEL_MODE_EVAL = "true"   # "true" or "random"
GEN_NORM = "ln"                # "bn" or "ln"

RANDOM_MISS = True
PROPORTION_TO_ZERO = 0.8
MISS_ZERO = False

CUDA_DEVICE = 0
FL_EPOCH = 10  # kept for compatibility with original naming (not used)

PRINT_FREQ = 5
BATCH_SIZE = 256
NUM_WORKERS = 0
EPOCHS = 30
LEARNING_RATE = 1e-3

MODEL_NAME = "MyMMmodel"
DATASET_NAME = "Food101"
NUM_CLASS = 101  # will be overwritten by dataset file if needed
SYNC_BN = False
TRIAL = "0"

EMB_PATH = "/data/wangjiayi/dataset/dataset/Food-101/imagebind_embeddings.pt"
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1

NUM_USERS = 10
IID_SEED = 2020
PARTITION = "iid"  # "iid" or "noniid"
NONIID_ALPHA = 0.5
NONIID_MIN_SIZE = 10
LOCAL_EPOCHS = 1

ENC_HIDDEN_DIM = 1024
ENC_OUT_DIM = 0
ENC_DROPOUT = 0.0

MISS_MODALITY = "text"  # "text" / "image" / "none"
MISS_RATE = 0.8

# Dims inferred from embedding file (set in `main()` via util.set_loader return values).
IMG_EMB_DIM = None
TXT_EMB_DIM = None
ENC_OUT_DIM_ACTUAL = None
NUM_CLASS_ACTUAL = None



def train_multi(train_loader, model, criterion, optimizer, gen_optimizer, epoch, gen, last_model):
    """one epoch training"""
    model.train()
    # 仅在存在缺失模态时才启用生成器蒸馏
    miss = model.miss_modal
    apply_distill = bool(DISTILL) and len(miss) > 0
    if apply_distill:
        gen.train()
    print('-----------MISS MODAL-----------:', miss)
    ensemble_loss = nn.KLDivLoss(reduction="batchmean")
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()


    #time.sleep(1)  # 暂停1秒，以便记录下一次状态
    end = time.time()
    for idx, (input_data1, input_data2,  labels) in enumerate(train_loader):
        data_time.update(time.time() - end)
        # print(gen)
        zero_indices = []
        label_missing_indices = []
        if torch.cuda.is_available():
            input_data1 = input_data1.cuda(int(CUDA_DEVICE))
            input_data2 = input_data2.cuda(int(CUDA_DEVICE))
            labels = labels.cuda(int(CUDA_DEVICE))
        bsz = input_data1.shape[0]
        if bool(MISS_ZERO):
            # print(model.miss_modal)
            # if len(model.miss_modal)!=0:
            #     print('input1==0')
            num_elements_to_zero = int(bsz * float(PROPORTION_TO_ZERO))
            zero_indices = sorted(random.sample(range(bsz), num_elements_to_zero)) if num_elements_to_zero > 0 else []
            input_data2[zero_indices] = torch.zeros_like(input_data2[zero_indices]).cuda(int(CUDA_DEVICE))
        elif bool(RANDOM_MISS):
            num_elements_to_zero = int(bsz * model.miss_rate)
            zero_indices = sorted(random.sample(range(bsz), num_elements_to_zero)) if num_elements_to_zero > 0 else []


            if len(model.miss_modal)>0:
                if model.miss_modal[0]==1:
                        # print([1])
                        input_data1[zero_indices] = torch.zeros_like(input_data1[zero_indices].cuda(int(CUDA_DEVICE)))
                else :
                        # print([2])
                        input_data2[zero_indices] = torch.zeros_like(input_data2[zero_indices].cuda(int(CUDA_DEVICE)))
            else:
                pass
        else:
            pass
        if bool(PROX):
            proximal_term = 0.0
            global_model=copy.deepcopy(model)
            for w, w_t in zip(last_model.parameters(), global_model.parameters()):
                proximal_term += (w - w_t).norm(2)

        # ----------------------------
        # Label missing simulation (NO new args):
        # Use the same effective missing rate as modality missing uses in this batch, but sample independently.
        # If a sample's label is treated as missing, it should NOT:
        # - contribute to supervised classification loss / accuracy
        # - use generator to reconstruct missing modality during classifier training
        # ----------------------------
        if bool(MISS_ZERO):
            eff_label_miss_rate = float(PROPORTION_TO_ZERO)
        else:
            eff_label_miss_rate = float(model.miss_rate)

        num_labels_to_drop = int(bsz * eff_label_miss_rate)
        if num_labels_to_drop > 0:
            label_missing_indices = sorted(random.sample(range(bsz), num_labels_to_drop))
        else:
            label_missing_indices = []

        if len(label_missing_indices) == 0:
            sup_indices = list(range(bsz))
        else:
            sup_indices = [i for i in range(bsz) if i not in label_missing_indices]

        # compute logits
        # If some samples have missing modality in this batch, feed classifier with:
        #   [complete modality feature] + [reconstructed missing modality feature]
        # Otherwise, use the original full modalities.
        if len(zero_indices) > 0 and len(model.miss_modal) > 0:
            if ENC_OUT_DIM_ACTUAL is None:
                raise RuntimeError("ENC_OUT_DIM_ACTUAL not initialized. Call set_loader() before training.")
            d = int(ENC_OUT_DIM_ACTUAL)
            img_feat = model.encoder.encoder_1(input_data1)  # [B, d]
            txt_feat = model.encoder.encoder_2(input_data2)  # [B, d]

            # Only reconstruct for samples whose labels are NOT missing.
            # (Label-missing samples should not use generator reconstruction during classifier training.)
            recon_indices = sorted(set(zero_indices).intersection(set(sup_indices)))
            if len(recon_indices) > 0:
                recon_idx_t = torch.as_tensor(recon_indices, device=input_data1.device, dtype=torch.long)

                gen_out_part = gen(
                    fedmobile_gen_yr(
                        labels.index_select(0, recon_idx_t),
                        "train",
                        num_class=int(NUM_CLASS_ACTUAL),
                        gen_label_mode_train=str(GEN_LABEL_MODE_TRAIN),
                        gen_label_mode_eval=str(GEN_LABEL_MODE_EVAL),
                    )
                )
                gen_feat_part = gen_out_part["output"]  # [N, 2*d]
                if gen_feat_part.dim() != 2 or gen_feat_part.size(1) < 2 * d:
                    raise ValueError(
                        f"Generator output has invalid shape {tuple(gen_feat_part.shape)}; expected [N, >={2*d}]"
                    )

                if model.miss_modal[0] == 1:
                    # image missing -> replace image feature with reconstructed image feature (first half)
                    img_feat = img_feat.clone()
                    img_feat[recon_idx_t] = gen_feat_part[:, :d]
                else:
                    # text missing -> replace text feature with reconstructed text feature (second half)
                    txt_feat = txt_feat.clone()
                    txt_feat[recon_idx_t] = gen_feat_part[:, d:d + d]

            feature = torch.cat([img_feat, txt_feat], dim=1)
            output = model.classifier(feature)
        else:
            output, feature = model(input_data1, input_data2)

        # Label missing: only compute supervised loss on samples whose labels are kept.
        if len(sup_indices) > 0:
            if bool(PROX):
                loss = criterion(output[sup_indices], labels[sup_indices]) + 0.005 * proximal_term
            else:
                loss = criterion(output[sup_indices], labels[sup_indices])
        else:
            loss = torch.tensor(0.0).cuda(int(CUDA_DEVICE))
            if bool(PROX):
                loss += 0.005 * proximal_term

        if apply_distill:
            # Restore the original distillation logic:
            # - use true labels (only on supervised samples) for KL term
            # - also use random labels for CE term
            # - generator is UPDATED here by backprop (so only when supervised labels exist)
            if len(sup_indices) > 0:
                # True-label branch (only for supervised samples)
                yr = fedmobile_gen_yr(
                    labels[sup_indices],
                    "train",
                    num_class=int(NUM_CLASS_ACTUAL),
                    gen_label_mode_train=str(GEN_LABEL_MODE_TRAIN),
                    gen_label_mode_eval=str(GEN_LABEL_MODE_EVAL),
                )
                gen_out = gen(yr)
                out_gen, _ = model(gen_out['output'], None, latent=True)
                loss_kl = ensemble_loss(
                    F.log_softmax(output[sup_indices] / 0.5, dim=1),
                    F.softmax(out_gen / 0.5, dim=1),
                )

                # Random-label branch (same as original AD logic)
                if NUM_CLASS_ACTUAL is None:
                    raise RuntimeError("NUM_CLASS_ACTUAL not initialized. Call set_loader() before training.")
                sampled_y = np.random.choice(int(NUM_CLASS_ACTUAL), size=bsz)
                sampled_y = torch.tensor(sampled_y).cuda(int(CUDA_DEVICE))
                gen_out_sampled = gen(sampled_y)
                out_gen_sampled, _ = model(gen_out_sampled['output'], None, latent=True)
                loss_t = torch.mean(
                    gen.crossentropy_loss(F.log_softmax(out_gen_sampled, dim=1), sampled_y)
                )

                loss_gen = 1 / 2 * loss_kl + 1 / 2 * loss_t
                loss = 1 / 2 * loss_gen + 1 / 2 * loss
            else:
                # If no supervised labels in this batch, do not update generator via distillation.
                pass

        if len(sup_indices) > 0:
            acc1, acc5 = accuracy(output[sup_indices], labels[sup_indices], topk=(1, 5))
        else:
            acc1, acc5 = [torch.tensor([0.0]).cuda(int(CUDA_DEVICE))], [torch.tensor([0.0]).cuda(int(CUDA_DEVICE))]

        # update metric (report supervised metrics only on samples that still have labels)
        sup_n = int(len(sup_indices))
        if sup_n > 0:
            losses.update(loss.item(), sup_n)
            top1.update(acc1[0], sup_n)

        # SGD
        optimizer.zero_grad()
        if apply_distill and len(sup_indices) > 0:
            gen_optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if apply_distill and len(sup_indices) > 0:
            gen_optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        # print info
        # print('Train: [{0}][{1}/{2}]\t'
        #           'BT {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
        #           'DT {data_time.val:.3f} ({data_time.avg:.3f})\t'
        #           'loss {loss.val:.3f} ({loss.avg:.3f})\t'
        #           'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
        #             'MISS_MODAL {miss})\t'.format(
        #         epoch, idx + 1, len(train_loader), batch_time=batch_time,
        #         data_time=data_time, loss=losses, top1=top1,miss=miss))
        sys.stdout.flush()

    # Return both loss and training top-1 for overfitting diagnosis
    return losses.avg, top1.avg, copy.deepcopy(model)


def evaluate_global(epoch, glob_model, val_loader_dict, gen=None, split_name: str = "VAL"):
    """
    Evaluate aggregated global model on the union validation set.
    """
    if not val_loader_dict:
        return 0.0

    # Build union of validation indices
    subsets = [dl.dataset for dl in val_loader_dict.values()]
    base_dataset = subsets[0].dataset if hasattr(subsets[0], "dataset") else subsets[0]

    all_indices = []
    for ss in subsets:
        if hasattr(ss, "indices"):
            all_indices.extend(list(ss.indices))
        else:
            # If not a subset, we can't easily union by index, fallback to just one
            pass

    if not all_indices:
        return 0.0

    all_indices = sorted(set(int(i) for i in all_indices))
    global_subset = torch.utils.data.Subset(base_dataset, all_indices)
    global_loader = torch.utils.data.DataLoader(
        global_subset,
        batch_size=int(BATCH_SIZE),
        num_workers=int(NUM_WORKERS),
        pin_memory=True,
        shuffle=False,
        drop_last=False,
    )

    glob_model.cuda(int(CUDA_DEVICE))
    glob_model.eval()

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05).cuda(int(CUDA_DEVICE))
    losses = AverageMeter()
    top1 = AverageMeter()
    # optional: ORACLE generator-fused evaluation (not affected by miss_rate)
    eval_missing = bool(DISTILL) if EVAL_MISSING is None else bool(EVAL_MISSING)
    if eval_missing:
        losses_mis = AverageMeter()
        top1_mis = AverageMeter()
        # additional mode (no label for reconstruction): if text is missing, impute zeros
        # This does NOT use generator and does NOT use labels.
        if str(MISS_MODALITY) == "text":
            losses_mis_zero = AverageMeter()
            top1_mis_zero = AverageMeter()
    # optional: miss-rate simulated evaluation (affected by miss_rate)
    # User request: simulate "label missing" (not modality missing) at evaluation time:
    # - randomly mark miss_rate fraction of samples as "no label" (for routing only; GT labels still exist for metrics)
    # - "has label" samples: use image embedding + generator reconstructed text embedding (conditioned on TRUE labels)
    # - "no label" samples: keep original Real+Real output from raw inputs
    do_missrate_eval = float(MISS_RATE) > 0.0
    if do_missrate_eval:
        losses_mr = AverageMeter()
        top1_mr = AverageMeter()
        # variant: when (label missing & text missing), use image + gen(text) with RANDOM labels (instead of zero text)
        losses_mr_rand = AverageMeter()
        top1_mr_rand = AverageMeter()

    with torch.no_grad():
        for idx, (input_data1, input_data2, labels) in enumerate(global_loader):
            input_data1 = input_data1.float().cuda(int(CUDA_DEVICE))
            input_data2 = input_data2.float().cuda(int(CUDA_DEVICE))
            labels = labels.cuda(int(CUDA_DEVICE))
            bsz = labels.shape[0]

            # Base evaluation (no missing): always use original full modalities
            output, _ = glob_model(input_data1, input_data2)
            loss = criterion(output, labels)

            acc1, _ = accuracy(output, labels, topk=(1, 5))
            losses.update(loss.item(), bsz)
            top1.update(acc1[0], bsz)

            # miss-rate simulated evaluation (label-missing + text-embedding-missing routing):
            # - Randomly choose miss_rate fraction as "label missing" (routing only; GT labels still exist for metrics)
            # - Randomly choose miss_rate fraction as "text embedding missing"
            # Routing (as requested, hierarchical):
            #   1) If label exists -> ALWAYS use image embedding + generator reconstructed text embedding
            #   2) Else (label missing):
            #        - if text exists  -> keep original Real+Real output
            #        - if text missing -> use image embedding + ZERO text embedding
            if do_missrate_eval:
                if gen is None:
                    raise ValueError(
                        "miss-rate simulated Global Eval requires gen!=None in evaluate_global "
                        "(to generate reconstructed text features for has-label samples)."
                    )
                miss_rate = float(MISS_RATE)
                miss_rate = max(0.0, min(1.0, miss_rate))
                # deterministic per-epoch/per-batch sampling without affecting global RNG
                seed_base = int(IID_SEED)
                rng_label = random.Random(seed_base + int(epoch) * 100000 + int(idx) * 10 + 1)
                rng_text = random.Random(seed_base + int(epoch) * 100000 + int(idx) * 10 + 2)
                rng_rand_y = random.Random(seed_base + int(epoch) * 100000 + int(idx) * 10 + 3)

                num_label_to_drop = int(bsz * miss_rate)
                num_text_to_drop = int(bsz * miss_rate)

                label_missing_set = set(rng_label.sample(range(bsz), num_label_to_drop)) if num_label_to_drop > 0 else set()
                text_missing_set = set(rng_text.sample(range(bsz), num_text_to_drop)) if num_text_to_drop > 0 else set()

                # Indices by hierarchical routing:
                # - L: label exists (regardless of text missing) -> override with img_emb + gen_recon_text
                # - D: label missing & text missing -> override with img_emb + zero_text
                idx_L = [i for i in range(bsz) if (i not in label_missing_set)]
                idx_D = [i for i in range(bsz) if (i in label_missing_set) and (i in text_missing_set)]

                out_mixed = output  # default: keep Real+Real for all
                if len(idx_L) > 0 or len(idx_D) > 0:
                    if ENC_OUT_DIM_ACTUAL is None:
                        raise RuntimeError("ENC_OUT_DIM_ACTUAL not initialized. Call set_loader() before evaluation.")
                    d = int(ENC_OUT_DIM_ACTUAL)
                    img_feat = glob_model.encoder.encoder_1(input_data1)  # [B, d]
                    out_mixed = output.clone()

                    if len(idx_L) > 0:
                        idx_L_t = torch.as_tensor(idx_L, device=labels.device, dtype=torch.long)
                        gen_out_l = gen(labels.index_select(0, idx_L_t).view(-1).to(dtype=torch.long))
                        gen_feat_l = gen_out_l["output"]  # [N, 2*d]
                        if gen_feat_l.dim() != 2 or gen_feat_l.size(1) < 2 * d:
                            raise ValueError(
                                f"Generator output has invalid shape {tuple(gen_feat_l.shape)}; expected [N, >={2*d}]"
                            )
                        txt_gen_l = gen_feat_l[:, d:d + d]
                        out_l = glob_model.classifier(torch.cat([img_feat.index_select(0, idx_L_t), txt_gen_l], dim=1))
                        out_mixed[idx_L_t] = out_l

                    if len(idx_D) > 0:
                        idx_D_t = torch.as_tensor(idx_D, device=labels.device, dtype=torch.long)
                        zero_txt = torch.zeros((idx_D_t.numel(), d), device=labels.device, dtype=img_feat.dtype)
                        out_d = glob_model.classifier(torch.cat([img_feat.index_select(0, idx_D_t), zero_txt], dim=1))
                        out_mixed[idx_D_t] = out_d

                loss_mr = criterion(out_mixed, labels)
                acc1_mr, _ = accuracy(out_mixed, labels, topk=(1, 5))
                losses_mr.update(loss_mr.item(), bsz)
                top1_mr.update(acc1_mr[0], bsz)

                # Variant metric: same sampling/idx_L/idx_D, but when (label missing & text missing),
                # replace zero_txt with generator reconstructed text using RANDOM labels.
                out_mixed_rand = out_mixed  # reuse if no idx_D
                if len(idx_D) > 0:
                    if ENC_OUT_DIM_ACTUAL is None:
                        raise RuntimeError("ENC_OUT_DIM_ACTUAL not initialized. Call set_loader() before evaluation.")
                    d = int(ENC_OUT_DIM_ACTUAL)
                    img_feat = glob_model.encoder.encoder_1(input_data1)  # [B, d]
                    idx_D_t = torch.as_tensor(idx_D, device=labels.device, dtype=torch.long)
                    out_mixed_rand = out_mixed.clone()

                    if NUM_CLASS_ACTUAL is None:
                        raise RuntimeError("NUM_CLASS_ACTUAL not initialized. Call set_loader() before evaluation.")
                    n_class = int(NUM_CLASS_ACTUAL)
                    rand_y = [rng_rand_y.randrange(n_class) for _ in range(int(idx_D_t.numel()))]
                    rand_y = torch.tensor(rand_y, device=labels.device, dtype=torch.long)
                    gen_out_d = gen(rand_y)
                    gen_feat_d = gen_out_d["output"]  # [N, 2*d]
                    if gen_feat_d.dim() != 2 or gen_feat_d.size(1) < 2 * d:
                        raise ValueError(
                            f"Generator output has invalid shape {tuple(gen_feat_d.shape)}; expected [N, >={2*d}]"
                        )
                    txt_gen_d = gen_feat_d[:, d:d + d]
                    out_d_rand = glob_model.classifier(torch.cat([img_feat.index_select(0, idx_D_t), txt_gen_d], dim=1))
                    out_mixed_rand[idx_D_t] = out_d_rand

                loss_mr_r = criterion(out_mixed_rand, labels)
                acc1_mr_r, _ = accuracy(out_mixed_rand, labels, topk=(1, 5))
                losses_mr_rand.update(loss_mr_r.item(), bsz)
                top1_mr_rand.update(acc1_mr_r[0], bsz)

            # missing-modality evaluation:
            # ORACLE generator-fused evaluation:
            # classifier input = [complete modality feature] + [generated missing modality feature conditioned on TRUE labels]
            # This path intentionally ignores miss_rate (no sampling/masking).
            if eval_missing and str(MISS_MODALITY) != "none":
                if gen is None:
                    raise ValueError("eval_missing=True requires gen!=None in evaluate_global (to generate missing modality features).")
                if ENC_OUT_DIM_ACTUAL is None:
                    raise RuntimeError("ENC_OUT_DIM_ACTUAL not initialized. Call set_loader() before evaluation.")
                d = int(ENC_OUT_DIM_ACTUAL)
                img_feat = glob_model.encoder.encoder_1(input_data1)
                txt_feat = glob_model.encoder.encoder_2(input_data2)

                # ORACLE: generator is conditioned on true labels at eval
                gen_out = gen(labels.view(-1).to(dtype=torch.long))
                gen_feat = gen_out["output"]
                if gen_feat.dim() != 2 or gen_feat.size(1) < 2 * d:
                    raise ValueError(f"Generator output has invalid shape {tuple(gen_feat.shape)}; expected [B, >={2*d}]")
                if str(MISS_MODALITY) == "image":
                    img_feat = gen_feat[:, :d]
                else:
                    txt_feat = gen_feat[:, d:d + d]

                out_m = glob_model.classifier(torch.cat([img_feat, txt_feat], dim=1))
                loss_m = criterion(out_m, labels)
                acc1_m, _ = accuracy(out_m, labels, topk=(1, 5))
                losses_mis.update(loss_m.item(), bsz)
                top1_mis.update(acc1_m[0], bsz)

                # No-label reconstruction baseline: for missing text, use all-zero text embedding
                # (i.e., "text missing -> reconstruct with 0").
                if str(MISS_MODALITY) == "text":
                    zero_txt_in = torch.zeros_like(input_data2)
                    out0, _ = glob_model(input_data1, zero_txt_in)
                    loss0 = criterion(out0, labels)
                    acc1_0, _ = accuracy(out0, labels, topk=(1, 5))
                    losses_mis_zero.update(loss0.item(), bsz)
                    top1_mis_zero.update(acc1_0[0], bsz)

    prefix = str(split_name).upper()
    print(f"[Global Eval/{prefix} - FullModal(Real+Real)] Epoch {epoch}: "
          f"Loss {losses.avg:.4f}, Top-1 Acc {top1.avg:.2f}%, Samples {len(all_indices)}")
    if eval_missing:
        print(f"[Global Eval/{prefix} - GenFuse(TrueY+Real)] Epoch {epoch}: "
              f"Loss {losses_mis.avg:.4f}, Top-1 Acc {top1_mis.avg:.2f}%")
        if str(MISS_MODALITY) == "text":
            print(f"[Global Eval/{prefix} - ZeroText(0-impute, no-label)] Epoch {epoch}: "
                  f"Loss {losses_mis_zero.avg:.4f}, Top-1 Acc {top1_mis_zero.avg:.2f}%")
    if do_missrate_eval:
        print(f"[Global Eval/{prefix} - MissRateSim] Epoch {epoch}: "
              f"Loss {losses_mr.avg:.4f}, Top-1 Acc {top1_mr.avg:.2f}%")
        print(f"[Global Eval/{prefix} - MissRateSimRandY] Epoch {epoch}: "
              f"Loss {losses_mr_rand.avg:.4f}, Top-1 Acc {top1_mr_rand.avg:.2f}%")
    return top1.avg




def model_agg_normal(model_dict, val_loader, criterion, last_glob_acc, last_last_glob_acc):
    def get_model_name(model_dict):
        model_name = []
        para_num= {'e1':[],'e2':[],'e3':[],"c1":[],"c2":[],"c3":[]}
        a_num,d_num,r_num,c_num=0,0,0,0
        for model_id, model in model_dict.items():
            if model.modality=='all':
                model_name.append(3)
                para_num['e1'].append(0)
                para_num['e2'].append(0)
                para_num['c1'].append(0)
                para_num['c2'].append(0)

        return model_name,para_num

    state_dicts = [m.state_dict() for m in model_dict.values()]
    if len(state_dicts) == 0:
        raise ValueError("model_dict is empty")

    avg_state = {}
    n = float(len(state_dicts))
    keys = list(state_dicts[0].keys())
    for k in keys:
        t0 = state_dicts[0][k]
        if torch.is_floating_point(t0):
            acc = torch.zeros_like(t0).cpu()
            for sd in state_dicts:
                acc += sd[k].cpu().to(acc.dtype)
            avg_state[k] = acc / n
        else:
            avg_state[k] = t0.cpu().clone()

    if NUM_CLASS_ACTUAL is None or IMG_EMB_DIM is None or TXT_EMB_DIM is None or ENC_OUT_DIM_ACTUAL is None:
        raise RuntimeError("Global dims not initialized. Call set_loader() before model_agg_normal().")
    glob_model = MyMMModel(
        int(NUM_CLASS_ACTUAL),
        None,
        None,
        img_dim=int(IMG_EMB_DIM),
        txt_dim=int(TXT_EMB_DIM),
        enc_hidden_dim=int(ENC_HIDDEN_DIM),
        enc_out_dim=int(ENC_OUT_DIM_ACTUAL),
        dropout=float(ENC_DROPOUT),
    )
    glob_model.load_state_dict(avg_state, strict=True)
    return glob_model

def gen_agg(gen_dict):
    # print(gen_dict.keys())
    if isinstance(gen_dict, list):
        d={}
        for idx,i in enumerate(gen_dict):
            d[idx]=i
        gen_dict=d
    for key in gen_dict.keys():
        model_parameters = [para for para in gen_dict[key].parameters()]
        break
    mean_parameters = [torch.zeros_like(param.data) for param in model_parameters]
    for name, gen_ in gen_dict.items():
        for params, mean_params in zip(gen_.parameters(), mean_parameters):
            mean_params += params.data
    for param in mean_parameters:
        param /= len(gen_dict)

    return mean_parameters


def model_evaluation_func(val_loader, model, glob, criterion):
    model.cuda(int(CUDA_DEVICE))
    model.eval()
    glob.cuda(int(CUDA_DEVICE))
    glob.eval()

    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()

    if NUM_CLASS_ACTUAL is None:
        raise RuntimeError("NUM_CLASS_ACTUAL not initialized. Call set_loader() before evaluation.")
    confusion = np.zeros((int(NUM_CLASS_ACTUAL), int(NUM_CLASS_ACTUAL)))

    with torch.no_grad():
        end = time.time()
        for idx, (input_data1, input_data2, labels) in enumerate(val_loader):

            if torch.cuda.is_available():
                input_data1 = input_data1.float().cuda(int(CUDA_DEVICE))
                input_data2 = input_data2.float().cuda(int(CUDA_DEVICE))
                labels = labels.cuda(int(CUDA_DEVICE))
            bsz = labels.shape[0]

            # forward: generate pseudo-features with generator, then classify with global model
            gen_out_t = model(
                fedmobile_gen_yr(
                    labels,
                    "eval",
                    num_class=int(NUM_CLASS_ACTUAL),
                    gen_label_mode_train=str(GEN_LABEL_MODE_TRAIN),
                    gen_label_mode_eval=str(GEN_LABEL_MODE_EVAL),
                )
            )
            out_gen, _ = glob(gen_out_t['output'], None, latent=True)
            # output, _ = model(input_data1, input_data2)
            loss = criterion(out_gen, labels)

            # update metric
            acc1, acc5 = accuracy(out_gen, labels, topk=(1, 5))
            # print(acc1)
            # print(acc5)
            losses.update(loss.item(), bsz)
            top1.update(acc1[0], bsz)

            # calculate and store confusion matrix


            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            # if idx % PRINT_FREQ == 0:
            #     print('Test: [{0}/{1}]\t'
            #           'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
            #           'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
            #           'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'.format(
            #         idx, len(val_loader), batch_time=batch_time,
            #         loss=losses, top1=top1))
    return top1.avg



def main():
    print(bool(MISS_ZERO))
    print(float(LEARNING_RATE))
    print(float(PROPORTION_TO_ZERO))
    pid = os.getpid()
    handle = None
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(int(CUDA_DEVICE))
    except Exception:
        handle = None
    random.seed(int(IID_SEED))
    np.random.seed(int(IID_SEED))

    train_loader_dict=dict()
    val_loader_dict=dict()
    model_dict=dict()
    gen_dict=dict()
    criterion_dict=dict()
    optimizers_dict=dict()
    gen_optimizers_dict=dict() # New: generator optimizers
    last_model=dict()
    usr_list=list(range(int(NUM_USERS)))
    modality_list=['all' for _ in usr_list]
    global IMG_EMB_DIM, TXT_EMB_DIM, NUM_CLASS_ACTUAL, ENC_OUT_DIM_ACTUAL
    (
        train_loader_dict,
        val_loader_dict,
        _,
        test_loader,
        img_dim,
        txt_dim,
        num_class,
        enc_out_dim_actual,
    ) = set_loader(
        usr_list,
        emb_path=str(EMB_PATH),
        train_ratio=float(TRAIN_RATIO),
        val_ratio=float(VAL_RATIO),
        iid_seed=int(IID_SEED),
        task="classification",
        partition=str(PARTITION),
        noniid_alpha=float(NONIID_ALPHA),
        noniid_min_size=int(NONIID_MIN_SIZE),
        batch_size=int(BATCH_SIZE),
        num_workers=int(NUM_WORKERS),
        enc_out_dim=int(ENC_OUT_DIM),
    )
    IMG_EMB_DIM = int(img_dim)
    TXT_EMB_DIM = int(txt_dim)
    NUM_CLASS_ACTUAL = int(num_class)
    ENC_OUT_DIM_ACTUAL = int(enc_out_dim_actual)
    try:
        train_sizes = [len(dl.dataset) for dl in train_loader_dict.values()]
        val_sizes = [len(dl.dataset) for dl in val_loader_dict.values()]
        print(f"[data] num_users={int(NUM_USERS)} num_class={int(NUM_CLASS_ACTUAL) if NUM_CLASS_ACTUAL is not None else -1} "
              f"train_total={sum(train_sizes)} val_total={sum(val_sizes)} "
              f"train_per_user~{int(np.mean(train_sizes))} val_per_user~{int(np.mean(val_sizes))}")
    except Exception as e:
        print(f"[data] summary unavailable: {e}")

    # print(test_list)
    # build model and criterion
    for idx,usr in enumerate(usr_list):
        model, criterion = set_model(
            modality_list[idx],
            miss_modality=str(MISS_MODALITY),
            miss_rate=float(MISS_RATE),
            num_class=int(NUM_CLASS_ACTUAL),
            img_dim=int(IMG_EMB_DIM),
            txt_dim=int(TXT_EMB_DIM),
            enc_hidden_dim=int(ENC_HIDDEN_DIM),
            enc_out_dim=int(ENC_OUT_DIM_ACTUAL),
            enc_dropout=float(ENC_DROPOUT),
            cuda_device=int(CUDA_DEVICE),
        )
        gen = set_gen_model(
            model,
            num_class=int(NUM_CLASS_ACTUAL),
            enc_out_dim=int(ENC_OUT_DIM_ACTUAL),
            gen_norm=str(GEN_NORM),
            cuda_device=int(CUDA_DEVICE),
        )
        # print(gen)
        # print(model)
        # w_parameter_init = get_model_array(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=float(LEARNING_RATE))
        gen_optimizer = torch.optim.Adam(gen.parameters(), lr=1e-3)
        gen_dict[usr]=gen
        model_dict[usr]=model
        last_model[usr]=model
        criterion_dict[usr]=criterion
        optimizers_dict[usr]=optimizer
        gen_optimizers_dict[usr]=gen_optimizer
        del model,criterion,optimizer,gen

    # build optimizer
    # print(model_dict)


    best_acc = 0
    record_loss = np.zeros(int(EPOCHS))
    record_dict=dict()
    record_glob=[]
    for usr in usr_list:
        record_dict[usr]=[]
    if NUM_CLASS_ACTUAL is None:
        raise RuntimeError("NUM_CLASS_ACTUAL not initialized. Call set_loader() before training.")
    ACC=1/float(int(NUM_CLASS_ACTUAL))*100
    recorded_data = []
    
    
    for epoch in range(1, int(EPOCHS) + 1):
        start_time = time.time()
        user_train_losses = []
        user_train_top1 = []

        for idx,usr in enumerate(usr_list):
            current_lr = optimizers_dict[usr].param_groups[0]['lr']
            print('start usr{} training (lr={:.6f})-------------------------------'.format(usr, current_lr))

            # Align with FedPPR/classification.py: 1 local epoch per federated round by default
            local_epochs = int(LOCAL_EPOCHS)
            time1 = time.time()
            for lp in range(local_epochs):
                loss, tr_top1, _last_model = train_multi(
                    train_loader_dict[usr],
                    model_dict[usr],
                    criterion_dict[usr],
                    optimizers_dict[usr],
                    gen_optimizers_dict[usr],
                    epoch,
                    gen_dict[usr],
                    last_model[usr]
                )
            print(f"User {usr} Train Loss: {loss:.4f}, Train Top-1: {float(tr_top1):.2f}%")
            user_train_losses.append(float(loss))
            user_train_top1.append(float(tr_top1))
            last_model[usr]=copy.deepcopy(_last_model)
            time2 = time.time()


            print('epoch {}, total time {:.2f}'.format(epoch, time2 - time1))

            record_loss[epoch - 1] = loss
        end_time = time.time()

        training_time = end_time - start_time

        # 记录CPU占用率
        cpu_usage = psutil.Process(pid).cpu_percent(interval=0.1)

        # 记录GPU占用率
        if handle is not None:
            try:
                gpu_utilization = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
            except Exception:
                gpu_utilization = -1
        else:
            gpu_utilization = -1

        recorded_data.append((training_time, cpu_usage, gpu_utilization))
        #print(recorded_data)
        if len(user_train_losses) > 0:
            print(f"[Train Summary] Epoch {epoch}: "
                  f"Avg Loss {float(np.mean(user_train_losses)):.4f}, "
                  f"Avg Top-1 {float(np.mean(user_train_top1)):.2f}%")

        if epoch-1==0:
            last_last_glob_acc=1/float(int(NUM_CLASS_ACTUAL))*100
        elif epoch-1==1:
            last_last_glob_acc=1/float(int(NUM_CLASS_ACTUAL))*100
        else:
            last_last_glob_acc=record_glob[epoch-3]
        glob_model=model_agg_normal(model_dict,val_loader_dict, torch.nn.CrossEntropyLoss().cuda(int(CUDA_DEVICE)),ACC,last_last_glob_acc)

        # Build a simple global generator (mean of client generators) for evaluation, if needed.
        # This does not change training; it's only for consistent eval when `--eval_gen_text` is enabled.
        global_gen = None
        if bool(EVAL_GEN_TEXT):
            try:
                global_gen = copy.deepcopy(gen_dict[0])
                mean_params = gen_agg(gen_dict)
                for new_params, old_params in zip(mean_params, global_gen.parameters()):
                    old_params.data.copy_(new_params)
                global_gen = global_gen.cuda(int(CUDA_DEVICE))
                global_gen.eval()
            except Exception:
                global_gen = None

        # Align with FedPPR/classification.py usage:
        # - use VAL for per-round model selection/monitoring
        # - also report TEST each round (no training feedback)
        if bool(EVAL_GLOBAL_EACH_ROUND):
            glob_val_acc = evaluate_global(epoch, glob_model, val_loader_dict, gen=global_gen, split_name="VAL")
            test_loader_dict = {0: test_loader} if test_loader is not None else {}
            glob_test_acc = evaluate_global(epoch, glob_model, test_loader_dict, gen=global_gen, split_name="TEST") if test_loader_dict else 0.0
            try:
                v = float(glob_val_acc)
            except Exception:
                v = glob_val_acc
            try:
                t = float(glob_test_acc)
            except Exception:
                t = glob_test_acc
            # Keep a single global-val metric history (align with classification.py: evaluate on global model).
            # This replaces the previous "avg over clients' val" bookkeeping.
            ACC = float(v)
            record_glob.append(float(v))
            # Optional one-line summary (commented by default to reduce log noise)
            # print(f"[Global Eval] Epoch {epoch}: VAL Top-1={v:.2f}%  TEST Top-1={t:.2f}%")


        # Broadcast aggregated model to all clients.
        # IMPORTANT: use state_dict to include BatchNorm buffers (running_mean/var).
        glob_state = glob_model.state_dict()
        for usr in usr_list:
            # Load global weights in-place to the model on its current device
            model_dict[usr].load_state_dict(glob_state, strict=True)
            # NOTE: Removed optimizer re-initialization per round to preserve Adam states.
            # This helps convergence when the model is near a local minimum.
            # if optimizers_dict[usr] is None:
            #     optimizers_dict[usr] = torch.optim.Adam(model_dict[usr].parameters(), lr=float(LEARNING_RATE))

        acc_num=0
        apply_distill_round = bool(DISTILL) and any(len(m.miss_modal) > 0 for m in model_dict.values())
        if apply_distill_round:
                num_clusters = 4
                sys_label=torch.tensor(np.random.choice(int(NUM_CLASS_ACTUAL), size=16)).cuda(int(CUDA_DEVICE))
                g_list=[]
                gen_means_dict={}
                model_k_mean=copy.deepcopy(gen_dict[0])
                new_gen_means_dict={}
                for name, gen_ in gen_dict.items():
                    gen_out=gen_(sys_label)
                    # print(gen_out['output'])
                    g_list.append(gen_out['output'].detach().cpu().numpy())
                # print(len(g_list))

                g_list=torch.tensor(g_list)
                g_list_reshape = g_list.reshape(g_list.shape[0], -1)
                cluster_ids_x, cluster_centers = kmeans(
                    X=torch.tensor(g_list_reshape), num_clusters=num_clusters, distance='euclidean', device=torch.device("cpu")
                )
                # print(cluster_ids_x)
                for i in range(num_clusters):
                    gen_means_dict[i]= []
                # print(cluster_centers)
                for idx,i in enumerate(cluster_ids_x):
                    gen_means_dict[i.item()].append(gen_dict[idx])
                # print(gen_means_dict)
                for idx,i in enumerate(range(num_clusters)):
                    model_para = gen_agg(gen_means_dict[i])
                    for new_params, old_params in zip(model_para, model_k_mean.parameters()):
                        old_params.data.copy_(new_params)
                    new_gen_means_dict[idx]=copy.deepcopy(model_k_mean)
                #print(new_gen_means_dict)

                model_test = copy.deepcopy(new_gen_means_dict[0])
                all_perms = list(itertools.permutations(list(new_gen_means_dict.keys())))
                # parem_sample=random.choices(all_perms,k=10)
                # print(parem_sample)
                marginal_contributions = []
                history = {}
                for perm in all_perms:
                    perm_values = {}
                    local_models = {}

                    for client_id in perm:
                        model = copy.deepcopy(new_gen_means_dict[client_id])
                        local_models[client_id] = model

                        # get the current index eg: (A,B,C) on the 2nd iter, the index is (A,B)
                        if len(perm_values.keys()) == 0:
                            index = (client_id,)
                        else:
                            index = tuple(sorted(list(tuple(perm_values.keys()) + (client_id,))))

                        if index in history.keys():
                            current_value = history[index]
                        else:
                            current_value=0
                            model_para = gen_agg(local_models)
                            for new_params, old_params in zip(model_para, model_test.parameters()):
                                old_params.data.copy_(new_params)

                            # print(model)
                            for model_id, model in model_dict.items():
                                model_dict[model_id].cuda(int(CUDA_DEVICE))
                                _current_value = model_evaluation_func(val_loader_dict[model_id], model_test,model_dict[model_id],
                                                                       torch.nn.CrossEntropyLoss().cuda(int(CUDA_DEVICE)))
                                current_value+=_current_value.item()
                            history[index] = current_value/len(model_dict)

                        perm_values[client_id] = max(0, current_value - sum(perm_values.values()))

                    marginal_contributions.append(perm_values)

                sv = {client_id: 0 for client_id in new_gen_means_dict.keys()}

                # sum the marginal contributions
                for perm in marginal_contributions:
                    for key, value in perm.items():
                        sv[key] += value

                # compute the average marginal contribution
                sv = {key: value / len(marginal_contributions) for key, value in sv.items()}
                print(sv)
                sv=list(sv.values())
                sum_sv=sum(sv)
                sv=[k/sum_sv for k in sv]
                print(sv)
                model_parameters = [para for para in new_gen_means_dict[0].parameters()]
                mean_parameters = [torch.zeros_like(param.data) for param in model_parameters]
                for idx,(name, gen_) in enumerate(new_gen_means_dict.items()):
                    S=sv[idx]
                    for idx,(params, mean_params) in enumerate(zip(gen_.parameters(), mean_parameters)):
                        mean_params += S*params.data
                        # else:
                        #     mean_params += 0.1*params.data

                # for param in mean_parameters:
                #     param /= len(gen_dict)
                for name, gen_ in gen_dict.items():
                        for new_params, old_params in zip(mean_parameters, gen_.parameters()):
                            old_params.data.copy_(new_params)
    
    try:
        pynvml.nvmlShutdown()
    except Exception:
        pass

if __name__ == '__main__':
    main()
