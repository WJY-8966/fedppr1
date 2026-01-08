import numpy as np
import torch
import torch.nn.functional as F
from typing import List

from trainer.classification.prototypes import kmeans_cosine


@torch.no_grad()
def build_prototypes_kmeans(
    txt_emb: torch.Tensor,
    indices_with_text: np.ndarray,
    num_prototypes: int,
    device: str,
    max_iter: int = 15,
    subsample: int = 50000,
    seed: int = 42,
) -> torch.Tensor:
    """
    普通 prototype 构建：
      - 只用“有文本”的样本的 txt embedding
      - k-means centers 作为 prototype bank
    """
    if len(indices_with_text) == 0:
        raise ValueError("No samples with text to build prototypes!")

    x = txt_emb[indices_with_text].to(device)  # [N_avail, D]
    n_avail = x.shape[0]
    if n_avail > subsample:
        rng = np.random.RandomState(seed)
        sub_idx = rng.choice(n_avail, size=subsample, replace=False)
        x = x[sub_idx]
        n_avail = subsample

    k = min(num_prototypes, n_avail)
    if k <= 0:
        return torch.empty(0, x.shape[1], device=device)
    centers = kmeans_cosine(F.normalize(x, dim=-1), k=k, max_iter=max_iter, seed=seed)
    return F.normalize(centers, dim=-1)


@torch.no_grad()
def build_prototypes_random(
    txt_emb: torch.Tensor,
    indices_with_text: np.ndarray,
    num_prototypes: int,
    device: str,
    seed: int = 42,
) -> torch.Tensor:
    if len(indices_with_text) == 0:
        raise ValueError("No samples with text to build prototypes!")
    x = txt_emb[indices_with_text].to(device)
    n = x.shape[0]
    k = min(num_prototypes, n)
    if k <= 0:
        return torch.empty(0, x.shape[1], device=device)
    rng = np.random.RandomState(seed)
    pick = rng.choice(n, size=k, replace=False)
    return F.normalize(x[pick].clone(), dim=-1)


@torch.no_grad()
def build_client_prototypes(
    txt_emb: torch.Tensor,
    client_train_idx: np.ndarray,
    has_text_mask: np.ndarray,
    device: str,
    num_prototypes: int,
    use_kmeans_prototype: bool = True,
    kmeans_max_iter: int = 15,
    kmeans_subsample: int = 50000,
    seed: int = 0,
) -> torch.Tensor:
    idx = client_train_idx[np.array(has_text_mask[client_train_idx], dtype=bool)]
    if use_kmeans_prototype:
        return build_prototypes_kmeans(
            txt_emb=txt_emb,
            indices_with_text=idx,
            num_prototypes=num_prototypes,
            device=device,
            max_iter=kmeans_max_iter,
            subsample=kmeans_subsample,
            seed=1000 + seed,
        )
    return build_prototypes_random(
        txt_emb=txt_emb,
        indices_with_text=idx,
        num_prototypes=num_prototypes,
        device=device,
        seed=1000 + seed,
    )


@torch.no_grad()
def build_global_prototypes_from_clients(
    txt_emb: torch.Tensor,
    client_splits: List[np.ndarray],
    has_text_mask: np.ndarray,
    device: str,
    num_prototypes: int,
    use_kmeans_prototype: bool = True,
    kmeans_max_iter: int = 15,
    kmeans_subsample: int = 50000,
):
    txt_emb = txt_emb.to(device)
    all_p = []
    for cid, idxs in enumerate(client_splits):
        pb = build_client_prototypes(
            txt_emb=txt_emb,
            client_train_idx=idxs,
            has_text_mask=has_text_mask,
            device=device,
            num_prototypes=num_prototypes,
            use_kmeans_prototype=use_kmeans_prototype,
            kmeans_max_iter=kmeans_max_iter,
            kmeans_subsample=kmeans_subsample,
            seed=cid,
        )
        all_p.append(pb)
    proto_bank = torch.cat(all_p, dim=0)
    print(f"[Global Proto] total prototypes = {proto_bank.shape[0]}")
    return proto_bank










