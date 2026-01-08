import numpy as np
import torch
from torch.utils.data import Dataset


# ==============================
# 3) Dataset
# ==============================
class FoodDatasetMissingText(Dataset):
    def __init__(
        self,
        img_emb: torch.Tensor,
        txt_emb: torch.Tensor,
        labels: torch.Tensor | None,
        indices: np.ndarray,
        has_text_mask: np.ndarray,
        has_label_mask: np.ndarray | None = None,
    ):
        assert img_emb.shape[0] == txt_emb.shape[0]
        if labels is not None:
            assert labels.shape[0] == img_emb.shape[0]
        self.img_emb = img_emb
        self.txt_emb = txt_emb
        self.labels = labels
        self.indices = indices
        self.has_text_mask = has_text_mask
        if has_label_mask is None:
            # retrieval-style: either no labels at all, or labels exist but are fully observed
            if labels is None:
                self.has_label_mask = np.zeros(int(img_emb.shape[0]), dtype=bool)
            else:
                self.has_label_mask = np.ones(int(img_emb.shape[0]), dtype=bool)
        else:
            self.has_label_mask = has_label_mask

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = int(self.indices[idx])
        if self.labels is None:
            label = torch.tensor(-1, dtype=torch.long)
        else:
            label = self.labels[real_idx]
        return {
            "img": self.img_emb[real_idx],
            "txt": self.txt_emb[real_idx],
            "label": label,
            "index": real_idx,
            "has_text": bool(self.has_text_mask[real_idx]),
            "has_label": bool(self.has_label_mask[real_idx]),
        }


class MultimodalEmbeddingDataset(Dataset):
    def __init__(self, img: torch.Tensor, txt: torch.Tensor, labels: torch.Tensor):
        super().__init__()
        self.img = img.float()
        self.txt = txt.float()
        labels = labels.long().view(-1)
        uniq = torch.unique(labels)
        uniq_sorted, _ = torch.sort(uniq)
        self.y = torch.searchsorted(uniq_sorted, labels).long()
        self.num_classes = int(uniq_sorted.numel())
        self.label_values = uniq_sorted

    def __len__(self):
        return int(self.y.shape[0])

    def __getitem__(self, idx):
        return self.img[idx], self.txt[idx], self.y[idx]