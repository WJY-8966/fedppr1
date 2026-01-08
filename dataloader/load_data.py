import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List


# ==============================
# 2) Load embeddings + labels
# ==============================
def load_embeddings(path: str) -> Dict[str, torch.Tensor]:
    print(f"Loading data from {path}...")
    data = torch.load(path, map_location="cpu")

    img_emb = torch.stack([item["image_embedding"] for item in data], dim=0).float()
    txt_emb = torch.stack([item["text_embedding"] for item in data], dim=0).float()

    img_emb = F.normalize(img_emb, dim=-1)
    txt_emb = F.normalize(txt_emb, dim=-1)
    return {"image": img_emb, "text": txt_emb}


def load_embeddings_with_labels(path: str) -> Dict[str, torch.Tensor]:
    print(f"Loading data from {path}...")
    data = torch.load(path, map_location="cpu")

    img_emb = torch.stack([item["image_embedding"] for item in data], dim=0).float()
    txt_emb = torch.stack([item["text_embedding"] for item in data], dim=0).float()

    first_label = data[0]["label"]
    if hasattr(first_label, "dim") and first_label.dim() > 0 and first_label.numel() > 1:
        labels = torch.stack([item["label"].argmax() for item in data]).long()
    else:
        labels = torch.tensor([int(item["label"]) for item in data], dtype=torch.long)

    img_emb = F.normalize(img_emb, dim=-1)
    txt_emb = F.normalize(txt_emb, dim=-1)
    return {"image": img_emb, "text": txt_emb, "label": labels}


def train_val_test_split_indices(n: int, train_ratio: float, val_ratio: float, seed: int = 42):
    rng = np.random.RandomState(seed)
    all_idx = np.arange(n)
    rng.shuffle(all_idx)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_idx = all_idx[:n_train]
    val_idx = all_idx[n_train : n_train + n_val]
    test_idx = all_idx[n_train + n_val :]
    return train_idx, val_idx, test_idx


def make_missing_masks(
    n: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    miss_text_train: float,
    miss_text_test: float,
    miss_label_train: float,
    miss_label_test: float,
    seed: int = 123,
):
    rng = np.random.RandomState(seed)
    has_text = np.ones(n, dtype=bool)
    has_label = np.ones(n, dtype=bool)

    # train text missing
    perm = rng.permutation(train_idx)
    m = int(len(train_idx) * miss_text_train)
    has_text[perm[:m]] = False

    # test text missing
    perm2 = rng.permutation(test_idx)
    m2 = int(len(test_idx) * miss_text_test)
    has_text[perm2[:m2]] = False

    # train label missing
    perm3 = rng.permutation(train_idx)
    ml = int(len(train_idx) * miss_label_train)
    has_label[perm3[:ml]] = False

    # test label missing
    perm4 = rng.permutation(test_idx)
    ml2 = int(len(test_idx) * miss_label_test)
    has_label[perm4[:ml2]] = False

    return has_text, has_label


def make_missing_masks_with_val(
    n: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    miss_text_train: float,
    miss_text_val: float,
    miss_text_test: float,
    miss_label_train: float,
    miss_label_val: float,
    miss_label_test: float,
    seed: int = 123,
):
    """
    Simulate missing text/label masks for train/val/test splits.
    Returns: (has_text, has_label) boolean arrays of length n.
    """
    rng = np.random.RandomState(seed)
    has_text = np.ones(n, dtype=bool)
    has_label = np.ones(n, dtype=bool)

    # train text missing
    perm = rng.permutation(train_idx)
    m = int(len(train_idx) * miss_text_train)
    has_text[perm[:m]] = False

    # val text missing
    permv = rng.permutation(val_idx)
    mv = int(len(val_idx) * miss_text_val)
    has_text[permv[:mv]] = False

    # test text missing
    perm2 = rng.permutation(test_idx)
    m2 = int(len(test_idx) * miss_text_test)
    has_text[perm2[:m2]] = False

    # train label missing
    perm3 = rng.permutation(train_idx)
    ml = int(len(train_idx) * miss_label_train)
    has_label[perm3[:ml]] = False

    # val label missing
    perm3v = rng.permutation(val_idx)
    mlv = int(len(val_idx) * miss_label_val)
    has_label[perm3v[:mlv]] = False

    # test label missing
    perm4 = rng.permutation(test_idx)
    ml2 = int(len(test_idx) * miss_label_test)
    has_label[perm4[:ml2]] = False

    return has_text, has_label


def make_missing_text_masks(
    n: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    miss_text_train: float,
    miss_text_test: float,
    seed: int = 123,
):
    rng = np.random.RandomState(seed)
    has_text = np.ones(n, dtype=bool)

    # train text missing
    perm = rng.permutation(train_idx)
    m = int(len(train_idx) * miss_text_train)
    has_text[perm[:m]] = False

    # test text missing
    perm2 = rng.permutation(test_idx)
    m2 = int(len(test_idx) * miss_text_test)
    has_text[perm2[:m2]] = False

    return has_text


def make_missing_text_masks_with_val(
    n: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    miss_text_train: float,
    miss_text_val: float,
    miss_text_test: float,
    seed: int = 123,
):
    """
    Simulate missing text masks for train/val/test splits.
    Returns: has_text boolean array of length n.
    """
    rng = np.random.RandomState(seed)
    has_text = np.ones(n, dtype=bool)

    # train text missing
    perm = rng.permutation(train_idx)
    m = int(len(train_idx) * miss_text_train)
    has_text[perm[:m]] = False

    # val text missing
    permv = rng.permutation(val_idx)
    mv = int(len(val_idx) * miss_text_val)
    has_text[permv[:mv]] = False

    # test text missing
    perm2 = rng.permutation(test_idx)
    m2 = int(len(test_idx) * miss_text_test)
    has_text[perm2[:m2]] = False

    return has_text


def iid_partition_indices(n_samples: int, num_users: int, seed: int = 42):
    """
    IID partition indices [0..n_samples-1] into num_users shards.
    Returns: dict {user_id: [indices...]}
    """
    if num_users <= 0:
        raise ValueError("num_users must be > 0")
    rng = np.random.RandomState(seed)
    all_idx = np.arange(n_samples)
    rng.shuffle(all_idx)
    splits = np.array_split(all_idx, num_users)
    return {user_id: splits[user_id].tolist() for user_id in range(num_users)}


def noniid_partition_indices_dirichlet(
    indices: np.ndarray,
    labels: np.ndarray,
    num_users: int,
    alpha: float = 0.5,
    seed: int = 42,
    min_size: int = 10,
):
    """
    Non-IID partition by Dirichlet distribution over classes.
    - indices: global indices to split (e.g., train_idx)
    - labels : labels aligned with indices (same length as indices), integer in [0, C-1]
    Returns: dict {user_id: [global_indices...]}
    """
    if num_users <= 0:
        raise ValueError("num_users must be > 0")
    if alpha <= 0:
        raise ValueError("alpha must be > 0")
    if len(indices) != len(labels):
        raise ValueError("indices and labels must have same length")

    rng = np.random.RandomState(seed)
    indices = np.asarray(indices)
    labels = np.asarray(labels).astype(np.int64)
    classes = np.unique(labels)

    class_to_indices = {}
    for c in classes:
        class_to_indices[int(c)] = indices[labels == c].copy()
        rng.shuffle(class_to_indices[int(c)])

    while True:
        client_indices = {u: [] for u in range(num_users)}
        for c in classes:
            c = int(c)
            c_idx = class_to_indices[c]
            if c_idx.size == 0:
                continue
            proportions = rng.dirichlet(alpha * np.ones(num_users))
            counts = (proportions * c_idx.size).astype(np.int64)
            diff = int(c_idx.size - counts.sum())
            if diff > 0:
                for k in rng.choice(num_users, size=diff, replace=True):
                    counts[int(k)] += 1
            elif diff < 0:
                for k in rng.choice(np.where(counts > 0)[0], size=-diff, replace=True):
                    counts[int(k)] -= 1
            start = 0
            for u in range(num_users):
                end = start + int(counts[u])
                if end > start:
                    client_indices[u].extend(c_idx[start:end].tolist())
                start = end

        sizes = np.array([len(v) for v in client_indices.values()], dtype=np.int64)
        if sizes.min() >= int(min_size) or int(min_size) <= 0:
            for u in range(num_users):
                rng.shuffle(client_indices[u])
            return client_indices
