from __future__ import print_function

import copy
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F

import sys

_FEDPPR_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _FEDPPR_ROOT not in sys.path:
    sys.path.insert(0, _FEDPPR_ROOT)

from utils.fedmobile_util import AverageMeter
from utils.fedmobile_util import fedmobile_set_loader, fedmobile_set_retrieval_model
from utils.seed import seed_torch
from trainer.fedavg import get_state_dict_cpu, load_state_dict, fedavg as fedavg_states
from trainer.retrieval.evaluator import recall_at_k


#
# ------------------------------
# Config (use plain constants instead of argparse)
# ------------------------------
CUDA_DEVICE = 0
SEED = 2020

NUM_USERS = 10
EPOCHS = 30
LOCAL_EPOCHS = 1

EMB_PATH = "/data/wangjiayi/dataset/dataset/Food-101/imagebind_embeddings.pt"
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
IID_SEED = 2020
PARTITION = "iid"  # "iid" or "noniid"
NONIID_ALPHA = 0.5
NONIID_MIN_SIZE = 10

BATCH_SIZE = 256
NUM_WORKERS = 0

LEARNING_RATE = 1e-3
GEN_NORM = "ln"  # "bn" or "ln"
ENC_OUT_DIM = 0  # 0 means auto from embedding file
ENC_HIDDEN_DIM = 1024
ENC_NORM = "ln"
RECON_SOURCE = "label"  # "label" or "image"

EVAL_EACH_ROUND = True
RECALL_KS = [1, 5, 10]
EVAL_MC = 5


def _retrieval_recon_loss(gen_txt: torch.Tensor, true_txt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    loss = MSE + (1 - cosine)
    return: (loss, mse, cos_loss)
    """
    mse = F.mse_loss(gen_txt, true_txt)
    cos = 1.0 - F.cosine_similarity(gen_txt, true_txt, dim=1).mean()
    loss = mse + cos
    return loss, mse, cos


def train_one_epoch_retrieval(train_loader, model: torch.nn.Module, optimizer, epoch: int) -> Dict[str, float]:
    model.train()
    losses = AverageMeter()
    losses_mse = AverageMeter()
    losses_cos = AverageMeter()
    batch_time = AverageMeter()

    end = time.time()

    for _, (img_emb, txt_emb, labels) in enumerate(train_loader):
        if torch.cuda.is_available():
            img_emb = img_emb.cuda(int(CUDA_DEVICE), non_blocking=True)
            txt_emb = txt_emb.cuda(int(CUDA_DEVICE), non_blocking=True)
            labels = labels.cuda(int(CUDA_DEVICE), non_blocking=True)
        # target: raw txt embedding (stays in the aligned image/text space)
        txt_tgt = txt_emb

        # reconstruct txt from chosen source
        gen_txt = model.reconstruct_txt(img_emb, labels)

        loss, mse, cos = _retrieval_recon_loss(gen_txt, txt_tgt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bsz = int(labels.size(0))
        losses.update(float(loss.item()), bsz)
        losses_mse.update(float(mse.item()), bsz)
        losses_cos.update(float(cos.item()), bsz)

        batch_time.update(time.time() - end)
        end = time.time()

    return {
        "loss": float(losses.avg),
        "mse": float(losses_mse.avg),
        "cos": float(losses_cos.avg),
        "time": float(batch_time.sum) if hasattr(batch_time, "sum") else float("nan"),
    }


@torch.no_grad()
def class_recall_at_k(
    query_emb: torch.Tensor,
    query_labels: torch.Tensor,
    item_emb: torch.Tensor,
    item_labels: torch.Tensor,
    k: int = 10,
    batch_size: int = 1024,
) -> float:
    """
    Class-level retrieval: hit if any of topK retrieved images has the same class label as the query.
    This is the meaningful metric when the query embedding is generated only from label (cannot identify instance).
    """
    query_emb = F.normalize(query_emb, dim=-1)
    item_emb = F.normalize(item_emb, dim=-1)
    n = int(query_emb.size(0))
    correct = 0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        q = query_emb[start:end]
        qy = query_labels[start:end]
        sim = q @ item_emb.t()
        _, topk_idx = torch.topk(sim, k=min(int(k), item_emb.size(0)), dim=-1)
        topk_labels = item_labels.index_select(0, topk_idx.reshape(-1)).view(topk_idx.shape)
        match = (topk_labels == qy.unsqueeze(-1)).any(dim=-1).float()
        correct += match.sum().item()
    return float(correct) / float(max(n, 1))


@torch.no_grad()
def evaluate_retrieval(model: torch.nn.Module, loader, split_name: str = "VAL") -> Dict[str, float]:
    model.eval()

    all_img = []
    all_qtxt = []
    all_txt_true = []
    all_labels = []

    for img_emb, txt_emb, labels in loader:
        if torch.cuda.is_available():
            img_emb = img_emb.cuda(int(CUDA_DEVICE), non_blocking=True)
            txt_emb = txt_emb.cuda(int(CUDA_DEVICE), non_blocking=True)
            labels = labels.cuda(int(CUDA_DEVICE), non_blocking=True)
        # MC-average to reduce randomness from eps sampling inside Generator.forward()
        qtxt_acc = None
        for s in range(int(max(1, int(EVAL_MC)))):
            # make MC deterministic across runs (but still different across samples)
            torch.manual_seed(int(SEED) + 100000 * s)
            torch.cuda.manual_seed_all(int(SEED) + 100000 * s)
            qtxt_s = model.reconstruct_txt(img_emb, labels)
            qtxt_acc = qtxt_s if qtxt_acc is None else (qtxt_acc + qtxt_s)
        qtxt = qtxt_acc / float(int(max(1, int(EVAL_MC))))
        all_img.append(img_emb.detach().cpu())
        all_qtxt.append(qtxt.detach().cpu())
        all_txt_true.append(txt_emb.detach().cpu())
        all_labels.append(labels.detach().cpu())

    all_img = torch.cat(all_img, dim=0)
    all_qtxt = torch.cat(all_qtxt, dim=0)
    all_txt_true = torch.cat(all_txt_true, dim=0)
    all_labels = torch.cat(all_labels, dim=0).view(-1).long()

    metrics = {}
    for k in [int(x) for x in RECALL_KS]:
        metrics[f"r@{k}"] = recall_at_k(all_qtxt, all_img, k=int(k))
        metrics[f"class_r@{k}"] = class_recall_at_k(all_qtxt, all_labels, all_img, all_labels, k=int(k))
        # Upper bound reference: use true text embeddings directly as query (oracle text->image retrieval)
        metrics[f"oracle_r@{k}"] = recall_at_k(all_txt_true, all_img, k=int(k))

    ks = [int(x) for x in RECALL_KS]
    ks_str = "/".join([str(k) for k in ks])
    vals_recon = "/".join([f"{metrics[f'r@{k}']*100:.2f}" for k in ks])
    vals_class = "/".join([f"{metrics[f'class_r@{k}']*100:.2f}" for k in ks])
    vals_oracle = "/".join([f"{metrics[f'oracle_r@{k}']*100:.2f}" for k in ks])
    print(f"[Retrieval/{split_name}] ReconTxt->Img  Recall@{ks_str} = {vals_recon} (MC={int(max(1, int(EVAL_MC)))})")
    print(f"[Retrieval/{split_name}] ClassHit@{ks_str} = {vals_class}")
    print(f"[Retrieval/{split_name}] OracleTxt->Img Recall@{ks_str} = {vals_oracle}")
    return metrics


def main():
    seed_torch(int(SEED))

    if not torch.cuda.is_available():
        raise RuntimeError("This script expects CUDA (Generator.forward() uses .cuda() internally).")

    torch.cuda.set_device(int(CUDA_DEVICE))
    cudnn.benchmark = True

    usr_list = list(range(int(NUM_USERS)))
    (
        train_loader_dict,
        _,
        global_val_loader,
        global_test_loader,
        img_dim,
        txt_dim,
        num_class,
        enc_out_dim,
    ) = fedmobile_set_loader(
        usr_list,
        emb_path=str(EMB_PATH),
        train_ratio=float(TRAIN_RATIO),
        val_ratio=float(VAL_RATIO),
        iid_seed=int(IID_SEED),
        task="retrieval",
        partition=str(PARTITION),
        noniid_alpha=float(NONIID_ALPHA),
        noniid_min_size=int(NONIID_MIN_SIZE),
        batch_size=int(BATCH_SIZE),
        num_workers=int(NUM_WORKERS),
        enc_out_dim=int(ENC_OUT_DIM),
    )

    # init per-client retrieval models (txt_encoder + generator)
    model_dict: Dict[int, torch.nn.Module] = {}
    opt_dict: Dict[int, torch.optim.Optimizer] = {}
    for u in usr_list:
        m = fedmobile_set_retrieval_model(
            recon_source=str(RECON_SOURCE),
            img_dim=int(img_dim),
            enc_out_dim=int(enc_out_dim),
            num_class=int(num_class),
            enc_hidden_dim=int(ENC_HIDDEN_DIM),
            enc_norm=str(ENC_NORM),
            gen_norm=str(GEN_NORM),
            cuda_device=int(CUDA_DEVICE),
        )
        opt_u = torch.optim.Adam(m.parameters(), lr=float(LEARNING_RATE))
        model_dict[u] = m
        opt_dict[u] = opt_u

    # initialize global state from client 0
    global_state = get_state_dict_cpu(model_dict[0])

    # federated training
    for epoch in range(1, int(EPOCHS) + 1):
        start_time = time.time()

        states: List[Dict[str, torch.Tensor]] = []
        weights: List[int] = []
        user_logs = []

        for u in usr_list:
            # load current global generator into client generator
            load_state_dict(model_dict[u], global_state)
            model_dict[u].cuda(int(CUDA_DEVICE))

            # local training
            for _ in range(int(LOCAL_EPOCHS)):
                log = train_one_epoch_retrieval(train_loader_dict[u], model_dict[u], opt_dict[u], epoch)
            user_logs.append(log)

            # collect state for aggregation
            ns = int(len(train_loader_dict[u].dataset))
            states.append(get_state_dict_cpu(model_dict[u]))
            weights.append(ns)

        # aggregate
        global_state = fedavg_states(states, weights)

        # broadcast (next round will load global_state again before training)
        elapsed = time.time() - start_time
        avg_loss = float(np.mean([x["loss"] for x in user_logs])) if user_logs else 0.0
        avg_mse = float(np.mean([x["mse"] for x in user_logs])) if user_logs else 0.0
        avg_cos = float(np.mean([x["cos"] for x in user_logs])) if user_logs else 0.0
        print(
            f"[Round {epoch:03d}] train loss={avg_loss:.6f} (mse={avg_mse:.6f}, cos={avg_cos:.6f}) "
            f"time={elapsed:.2f}s"
        )

        if bool(EVAL_EACH_ROUND):
            # build a global retrieval model instance for eval
            global_model = fedmobile_set_retrieval_model(
                recon_source=str(RECON_SOURCE),
                img_dim=int(img_dim),
                enc_out_dim=int(enc_out_dim),
                num_class=int(num_class),
                enc_hidden_dim=int(ENC_HIDDEN_DIM),
                enc_norm=str(ENC_NORM),
                gen_norm=str(GEN_NORM),
                cuda_device=int(CUDA_DEVICE),
            )
            load_state_dict(global_model, global_state)
            global_model.cuda(int(CUDA_DEVICE))
            global_model.eval()

            evaluate_retrieval(global_model, global_val_loader, split_name="VAL")
            evaluate_retrieval(global_model, global_test_loader, split_name="TEST")


if __name__ == "__main__":
    main()


