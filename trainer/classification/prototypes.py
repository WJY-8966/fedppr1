import numpy as np
import torch
import torch.nn.functional as F
from typing import List


# ==============================
# 5) KMeans (cosine)
# ==============================
def kmeans_cosine(x: torch.Tensor, k: int, max_iter: int = 12, seed: int = 42) -> torch.Tensor:
    """
    x: [N,D] normalized
    return centers: [k,D]
    """
    np.random.seed(seed)
    N, D = x.shape
    k = min(k, N)
    if k <= 0:
        return torch.empty(0, D, device=x.device)
    idx = np.random.choice(N, k, replace=False)
    centers = x[idx].clone()

    for _ in range(max_iter):
        with torch.no_grad():
            sim = x @ centers.t()
            assign = torch.argmax(sim, dim=1)

        new_centers = torch.zeros_like(centers)
        for c in range(k):
            mask = assign == c
            if mask.sum() > 0:
                new_centers[c] = x[mask].mean(dim=0)
            else:
                ridx = np.random.randint(N)
                new_centers[c] = x[ridx]
        centers = F.normalize(new_centers, dim=-1)
    return centers


# ==============================
# 6) Build prototypes per client (train-only)
#    - use ALL missing-modality samples (train split in that client)
#    - labeled: true class
#    - unlabeled: assign to nearest class center (computed from labeled subset)
#    outputs:
#      proto_bank: [P,D]
#      proto_class_id: [P]
# ==============================
@torch.no_grad()
def build_client_prototypes(
    txt_emb: torch.Tensor,
    labels: torch.Tensor,
    client_train_idx: np.ndarray,
    has_label_mask: np.ndarray,
    num_classes: int,
    seed: int = 0,
    num_cluster_per_class: int = 20,
    kmeans_max_iter: int = 15,
    kmeans_subsample_per_class: int = 5000,
):
    device = txt_emb.device
    D = txt_emb.shape[1]

    x_all = txt_emb[client_train_idx].to(device)  # [Nc, D]
    y_all = labels[client_train_idx].to(device)  # [Nc]
    hl_all = torch.tensor(has_label_mask[client_train_idx], device=device).bool()

    # class centers from labeled subset (client local)
    centers = torch.zeros(num_classes, D, device=device)
    counts = torch.zeros(num_classes, device=device)

    for c in range(num_classes):
        m = hl_all & (y_all == c)
        if m.sum() > 0:
            centers[c] = F.normalize(x_all[m].mean(dim=0), dim=-1)
            counts[c] = m.sum()

    global_mu = F.normalize(x_all.mean(dim=0), dim=-1)
    for c in range(num_classes):
        if counts[c] == 0:
            centers[c] = global_mu

    # pseudo labels for unlabeled
    sim_to_centers = x_all @ centers.t()  # [Nc, C]
    pseudo = torch.argmax(sim_to_centers, dim=1)
    y_mix = torch.where(hl_all, y_all, pseudo)

    # class-level prototypes
    proto_cls = centers.clone()
    proto_cls_id = torch.arange(num_classes, device=device, dtype=torch.long)

    # cluster-level prototypes per class
    proto_clusters = []
    proto_clusters_id = []
    rng = np.random.RandomState(1000 + seed)

    for c in range(num_classes):
        m = y_mix == c
        if m.sum() < 5:
            continue
        x_c = x_all[m]

        if x_c.shape[0] > kmeans_subsample_per_class:
            idx = rng.choice(x_c.shape[0], size=kmeans_subsample_per_class, replace=False)
            x_c = x_c[idx]

        k = min(num_cluster_per_class, x_c.shape[0])
        centers_c = kmeans_cosine(x_c, k=k, max_iter=kmeans_max_iter, seed=seed * 10 + c)
        centers_c = F.normalize(centers_c, dim=-1)
        proto_clusters.append(centers_c)
        proto_clusters_id.append(torch.full((centers_c.shape[0],), c, device=device, dtype=torch.long))

    if len(proto_clusters) > 0:
        proto_clusters = torch.cat(proto_clusters, dim=0)
        proto_clusters_id = torch.cat(proto_clusters_id, dim=0)
    else:
        proto_clusters = torch.empty(0, D, device=device)
        proto_clusters_id = torch.empty(0, dtype=torch.long, device=device)

    proto_bank = torch.cat([proto_cls, proto_clusters], dim=0)
    proto_class_id = torch.cat([proto_cls_id, proto_clusters_id], dim=0)

    return proto_bank, proto_class_id


@torch.no_grad()
def build_global_prototypes_from_clients(
    txt_emb: torch.Tensor,
    labels: torch.Tensor,
    client_splits: List[np.ndarray],
    has_label_mask: np.ndarray,
    num_classes: int,
    device: str,
    num_cluster_per_class: int = 20,
    kmeans_max_iter: int = 15,
    kmeans_subsample_per_class: int = 5000,
):
    txt_emb = txt_emb.to(device)
    all_p = []
    all_cid = []
    for cid, idxs in enumerate(client_splits):
        pb, pcid = build_client_prototypes(
            txt_emb=txt_emb,
            labels=labels.to(device),
            client_train_idx=idxs,
            has_label_mask=has_label_mask,
            num_classes=num_classes,
            seed=cid,
            num_cluster_per_class=num_cluster_per_class,
            kmeans_max_iter=kmeans_max_iter,
            kmeans_subsample_per_class=kmeans_subsample_per_class,
        )
        all_p.append(pb)
        all_cid.append(pcid)
    proto_bank = torch.cat(all_p, dim=0)
    proto_class_id = torch.cat(all_cid, dim=0)
    print(f"[Global Proto] total prototypes = {proto_bank.shape[0]}")
    return proto_bank, proto_class_id










