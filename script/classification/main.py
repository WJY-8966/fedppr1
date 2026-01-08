import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

# 允许直接运行本文件：
#   python /data/wangjiayi/fedppr/script/classification/main.py
_FEDPPR_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _FEDPPR_ROOT not in sys.path:
    sys.path.insert(0, _FEDPPR_ROOT)

from dataloader.dataset import FoodDatasetMissingText
from dataloader.load_data import (
    load_embeddings_with_labels,
    make_missing_masks,
    iid_partition_indices,
    train_val_test_split_indices,
)
from models.model import GlobalModel
from trainer.fedavg import fedavg, get_state_dict_cpu
from trainer.classification.evaluator import evaluate_modes
from trainer.classification.prototypes import build_global_prototypes_from_clients
from trainer.classification.trainer import local_update_e2e
from utils.seed import seed_torch


# ==============================
# 1) Config (moved from fedppr/config.py)
# ==============================
EMB_PATH = "/data/wangjiayi/dataset/dataset/Food-101/imagebind_embeddings.pt"  # <-- 改这里
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# dataset split
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
BATCH_SIZE = 256

# missing simulation (train/test mising ratios)
MISSING_TEXT_RATIO_TRAIN = 0.8
MISSING_TEXT_RATIO_TEST = 0.8
MISSING_LABEL_RATIO_TRAIN = 0.8
MISSING_LABEL_RATIO_TEST = 0.8

# ---------- FedAvg ----------
NUM_CLIENTS = 10
NUM_ROUNDS = 20
CLIENT_FRAC = 1.0  # fraction of clients per round
LOCAL_EPOCHS = 1  # epochs per client per round
LR = 1e-3
LOG_INTERVAL = 100

# ---------- Prototypes (per client, train-only) ----------
NUM_CLUSTER_PER_CLASS = 20
KMEANS_MAX_ITER = 15
KMEANS_SUBSAMPLE_PER_CLASS = 5000
TOPK = 8

# ---------- model dims ----------
HIDDEN_DIM = 1024
NUM_HEADS = 8
ATTN_DROPOUT = 0.1

ENC_HIDDEN = 1024
ENC_OUT_DIM_SAME_AS_INPUT = True

# ---------- reconstruction losses ----------
W_SUP_MSE = 1.0
W_SUP_COS = 1.0
PRIOR_WEIGHT_TEXT_AVAIL = 0.2
PRIOR_WEIGHT_TEXT_MISS = 0.5

# ---------- E2E distillation (logits) ----------
USE_LOGIT_KD = True
KD_T = 2.0
LAMBDA_KD = 2.0  # larger -> more distillation

# ---------- label-aware retrieval ----------
USE_LABEL_AWARE_TRAIN = True
USE_LABEL_AWARE_TEST = True

# evaluation modes
EVAL_USE_TRUE_TEXT_WHEN_AVAILABLE = True  # mixed-text: true if avail else recon


def main():
    seed_torch(2020)

    pack = load_embeddings_with_labels(EMB_PATH)
    img_emb = pack["image"]
    txt_emb = pack["text"]
    labels = pack["label"]

    N, D_img = img_emb.shape
    _, D_txt = txt_emb.shape
    num_classes = int(labels.max().item()) + 1
    print(f"Loaded N={N}, D_img={D_img}, D_txt={D_txt}, C={num_classes}")

    train_idx, val_idx, test_idx = train_val_test_split_indices(N, TRAIN_RATIO, VAL_RATIO, seed=42)
    print(f"Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    has_text_mask, has_label_mask = make_missing_masks(
        n=N,
        train_idx=train_idx,
        test_idx=test_idx,
        miss_text_train=MISSING_TEXT_RATIO_TRAIN,
        miss_text_test=MISSING_TEXT_RATIO_TEST,
        miss_label_train=MISSING_LABEL_RATIO_TRAIN,
        miss_label_test=MISSING_LABEL_RATIO_TEST,
        seed=123,
    )

    print(f"[Missing] Train text missing ratio ~= {1.0 - has_text_mask[train_idx].mean():.3f}")
    print(f"[Missing] Test  text missing ratio ~= {1.0 - has_text_mask[test_idx].mean():.3f}")
    print(f"[Missing] Train label missing ratio ~= {1.0 - has_label_mask[train_idx].mean():.3f}")
    print(f"[Missing] Test  label missing ratio ~= {1.0 - has_label_mask[test_idx].mean():.3f}")

    # ---- client splits (train only) ----
    _parts = iid_partition_indices(len(train_idx), NUM_CLIENTS, seed=7)
    client_splits = [np.array([int(train_idx[i]) for i in _parts[cid]], dtype=np.int64) for cid in range(NUM_CLIENTS)]
    print(f"[Fed] NUM_CLIENTS={NUM_CLIENTS}, avg client size={np.mean([len(x) for x in client_splits]):.1f}")

    # ---- build global prototypes from client local prototypes (train-only) ----
    proto_bank, proto_class_id = build_global_prototypes_from_clients(
        txt_emb=txt_emb,
        labels=labels,
        client_splits=client_splits,
        has_label_mask=has_label_mask,
        num_classes=num_classes,
        device=DEVICE,
        num_cluster_per_class=NUM_CLUSTER_PER_CLASS,
        kmeans_max_iter=KMEANS_MAX_ITER,
        kmeans_subsample_per_class=KMEANS_SUBSAMPLE_PER_CLASS,
    )

    # ---- dataloaders per client ----
    client_loaders = []
    for cid, idxs in enumerate(client_splits):
        ds = FoodDatasetMissingText(img_emb, txt_emb, labels, idxs, has_text_mask, has_label_mask)
        dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=False)
        client_loaders.append(dl)

    # ---- val/test loaders (global) ----
    val_set = FoodDatasetMissingText(img_emb, txt_emb, labels, val_idx, has_text_mask, has_label_mask)
    test_set = FoodDatasetMissingText(img_emb, txt_emb, labels, test_idx, has_text_mask, has_label_mask)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ---- initialize global model ----
    global_model = GlobalModel(
        D_img,
        D_txt,
        num_classes,
        hidden_dim=HIDDEN_DIM,
        topk=TOPK,
        num_heads=NUM_HEADS,
        attn_dropout=ATTN_DROPOUT,
        enc_hidden=ENC_HIDDEN,
        enc_out_dim_same_as_input=ENC_OUT_DIM_SAME_AS_INPUT,
    ).to(DEVICE)
    global_state = get_state_dict_cpu(global_model)

    # ---- FedAvg training (E2E+KD) ----
    for rnd in range(1, NUM_ROUNDS + 1):
        m = max(1, int(NUM_CLIENTS * CLIENT_FRAC))
        selected = np.random.choice(NUM_CLIENTS, size=m, replace=False)

        states = []
        weights = []

        for cid in selected:
            st, ns = local_update_e2e(
                global_state=global_state,
                loader=client_loaders[cid],
                proto_bank=proto_bank,
                proto_class_id=proto_class_id,
                dim_img=D_img,
                dim_txt=D_txt,
                num_classes=num_classes,
                lr=LR,
                local_epochs=LOCAL_EPOCHS,
                device=DEVICE,
                log_interval=LOG_INTERVAL,
                hidden_dim=HIDDEN_DIM,
                topk=TOPK,
                num_heads=NUM_HEADS,
                attn_dropout=ATTN_DROPOUT,
                enc_hidden=ENC_HIDDEN,
                enc_out_dim_same_as_input=ENC_OUT_DIM_SAME_AS_INPUT,
                w_sup_mse=W_SUP_MSE,
                w_sup_cos=W_SUP_COS,
                prior_weight_text_avail=PRIOR_WEIGHT_TEXT_AVAIL,
                prior_weight_text_miss=PRIOR_WEIGHT_TEXT_MISS,
                use_label_aware_train=USE_LABEL_AWARE_TRAIN,
                use_logit_kd=USE_LOGIT_KD,
                kd_t=KD_T,
                lambda_kd=LAMBDA_KD,
            )
            states.append(st)
            weights.append(ns)

        global_state = fedavg(states, weights)

        # eval each round
        metrics_val = evaluate_modes(
            global_state,
            val_loader,
            proto_bank,
            proto_class_id,
            D_img,
            D_txt,
            num_classes,
            device=DEVICE,
            use_label_aware_test=USE_LABEL_AWARE_TEST,
            hidden_dim=HIDDEN_DIM,
            topk=TOPK,
            num_heads=NUM_HEADS,
            attn_dropout=ATTN_DROPOUT,
            enc_hidden=ENC_HIDDEN,
            enc_out_dim_same_as_input=ENC_OUT_DIM_SAME_AS_INPUT,
        )
        metrics_test = evaluate_modes(
            global_state,
            test_loader,
            proto_bank,
            proto_class_id,
            D_img,
            D_txt,
            num_classes,
            device=DEVICE,
            use_label_aware_test=USE_LABEL_AWARE_TEST,
            hidden_dim=HIDDEN_DIM,
            topk=TOPK,
            num_heads=NUM_HEADS,
            attn_dropout=ATTN_DROPOUT,
            enc_hidden=ENC_HIDDEN,
            enc_out_dim_same_as_input=ENC_OUT_DIM_SAME_AS_INPUT,
        )

        print(
            f"\n[Round {rnd:02d}] VAL  oracle={metrics_val['oracle']*100:.2f} "
            f"recon={metrics_val['recon']*100:.2f} mixed={metrics_val['mixed']*100:.2f}"
        )
        print(
            f"[Round {rnd:02d}] TEST oracle={metrics_test['oracle']*100:.2f} "
            f"recon={metrics_test['recon']*100:.2f} mixed={metrics_test['mixed']*100:.2f}\n"
        )

    # final report
    metrics_test = evaluate_modes(
        global_state,
        test_loader,
        proto_bank,
        proto_class_id,
        D_img,
        D_txt,
        num_classes,
        device=DEVICE,
        use_label_aware_test=USE_LABEL_AWARE_TEST,
        hidden_dim=HIDDEN_DIM,
        topk=TOPK,
        num_heads=NUM_HEADS,
        attn_dropout=ATTN_DROPOUT,
        enc_hidden=ENC_HIDDEN,
        enc_out_dim_same_as_input=ENC_OUT_DIM_SAME_AS_INPUT,
    )
    print("=== Final TEST ===")
    print(f"[Oracle-Text] Acc = {metrics_test['oracle']*100:.2f}%")
    print(f"[Recon-Text]  Acc = {metrics_test['recon']*100:.2f}%")
    print(f"[Mixed-Text]  Acc = {metrics_test['mixed']*100:.2f}%")


if __name__ == "__main__":
    main()



