from __future__ import print_function

import math
import numpy as np
import torch
import torch.optim as optim
from typing import Dict, List, Tuple, Optional

class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        num_classes = output.size(1)
        maxk = min(max(topk), num_classes)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            k = min(k, num_classes)
            correct_k = correct[:k].contiguous().view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def fedmobile_partition_train_val(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y: np.ndarray,
    usr_list: List[int],
    *,
    partition: str = "iid",
    iid_seed: int = 2020,
    noniid_alpha: float = 0.5,
    noniid_min_size: int = 10,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    """
    FedMobile scripts shared partition logic (iid / dirichlet-noniid).
    Returns (train_parts, val_parts): user_id -> list[global_indices].
    """
    from dataloader.load_data import iid_partition_indices, noniid_partition_indices_dirichlet

    if str(partition) == "iid":
        train_parts = iid_partition_indices(len(train_idx), num_users=len(usr_list), seed=int(iid_seed))
        val_parts = iid_partition_indices(len(val_idx), num_users=len(usr_list), seed=int(iid_seed) + 1)
        train_parts = {u: [int(train_idx[i]) for i in part] for u, part in train_parts.items()}
        val_parts = {u: [int(val_idx[i]) for i in part] for u, part in val_parts.items()}
    else:
        y_train = y[train_idx]
        y_val = y[val_idx]
        train_parts = noniid_partition_indices_dirichlet(
            indices=train_idx,
            labels=y_train,
            num_users=len(usr_list),
            alpha=float(noniid_alpha),
            seed=int(iid_seed),
            min_size=int(noniid_min_size),
        )
        val_parts = noniid_partition_indices_dirichlet(
            indices=val_idx,
            labels=y_val,
            num_users=len(usr_list),
            alpha=float(noniid_alpha),
            seed=int(iid_seed) + 1,
            min_size=max(1, int(int(noniid_min_size) // 2)),
        )
    return train_parts, val_parts


def fedmobile_set_loader(
    usr_list: List[int],
    *,
    emb_path: str,
    train_ratio: float,
    val_ratio: float,
    iid_seed: int,
    task: str = "classification",
    partition: str = "iid",
    noniid_alpha: float = 0.5,
    noniid_min_size: int = 10,
    batch_size: int = 256,
    num_workers: int = 0,
    enc_out_dim: int = 0,
):

    from dataloader.load_data import train_val_test_split_indices, load_embeddings_with_labels
    from dataloader.dataset import MultimodalEmbeddingDataset

    emb = load_embeddings_with_labels(str(emb_path))
    dataset = MultimodalEmbeddingDataset(emb["image"], emb["text"], emb["label"])

    img_dim = int(dataset.img.shape[1])
    txt_dim = int(dataset.txt.shape[1])
    num_class = int(getattr(dataset, "num_classes", int(torch.unique(dataset.y).numel())))

    task = str(task).lower().strip()
    if task not in {"classification", "retrieval"}:
        raise ValueError(f"Unknown task={task!r}. Expected 'classification' or 'retrieval'.")

    if task == "retrieval":
        enc_out_dim_actual = int(txt_dim if int(enc_out_dim) <= 0 else int(enc_out_dim))
        if enc_out_dim_actual != int(txt_dim):
            raise ValueError(
                f"enc_out_dim must equal txt_emb_dim for retrieval. Got enc_out_dim={enc_out_dim_actual} txt_dim={txt_dim}"
            )
        if img_dim != txt_dim:
            raise ValueError(
                f"image/text embedding dims must match for recall@k. Got img_dim={img_dim} txt_dim={txt_dim}"
            )
    else:
        enc_out_dim_actual = int(img_dim if int(enc_out_dim) <= 0 else int(enc_out_dim))

    y = dataset.y.cpu().numpy()
    train_idx, val_idx, test_idx = train_val_test_split_indices(
        n=len(dataset),
        train_ratio=float(train_ratio),
        val_ratio=float(val_ratio),
        seed=int(iid_seed),
    )

    train_parts, val_parts = fedmobile_partition_train_val(
        train_idx,
        val_idx,
        y,
        usr_list,
        partition=str(partition),
        iid_seed=int(iid_seed),
        noniid_alpha=float(noniid_alpha),
        noniid_min_size=int(noniid_min_size),
    )

    train_loader_dict = {}
    val_loader_dict = {}
    for u in usr_list:
        u_train = [int(i) for i in train_parts[u]]
        u_val = [int(i) for i in val_parts[u]]
        train_loader_dict[u] = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, u_train),
            batch_size=int(batch_size),
            num_workers=int(num_workers),
            pin_memory=True,
            shuffle=True,
            drop_last=False,
        )
        val_loader_dict[u] = torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, u_val),
            batch_size=int(batch_size),
            num_workers=int(num_workers),
            pin_memory=True,
            shuffle=False,
            drop_last=False,
        )

    global_val_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, [int(i) for i in val_idx]),
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        pin_memory=True,
        shuffle=False,
        drop_last=False,
    )
    global_test_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, [int(i) for i in test_idx]),
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        pin_memory=True,
        shuffle=False,
        drop_last=False,
    )
    return (
        train_loader_dict,
        val_loader_dict,
        global_val_loader,
        global_test_loader,
        img_dim,
        txt_dim,
        num_class,
        enc_out_dim_actual,
    )


def fedmobile_set_retrieval_model(
    *,
    recon_source: str,
    img_dim: int,
    enc_out_dim: int,
    num_class: int,
    enc_hidden_dim: int = 1024,
    enc_norm: str = "ln",
    gen_norm: str = "ln",
    cuda_device: int = 0,
):
    from models.FedMobileModel import LabelGenRetrievalModel, Img2TxtRetrievalModel
    import torch.backends.cudnn as cudnn

    if str(recon_source) == "image":
        model = Img2TxtRetrievalModel(
            None,
            img_emb_dim=int(img_dim),
            enc_hidden_dim=int(enc_hidden_dim),
            enc_out_dim=int(enc_out_dim),
            enc_norm=str(enc_norm),
        )
    else:
        model = LabelGenRetrievalModel(
            None,
            enc_out_dim=int(enc_out_dim),
            num_class=int(num_class),
            gen_norm=str(gen_norm),
            cuda_device=int(cuda_device),
        )
    if torch.cuda.is_available():
        model = model.cuda(int(cuda_device))
        cudnn.benchmark = True
    return model


def fedmobile_set_model_classification(
    modality: str,
    *,
    miss_modality: str,
    miss_rate: float,
    num_class: int,
    img_dim: int,
    txt_dim: int,
    enc_hidden_dim: int,
    enc_out_dim: int,
    enc_dropout: float,
    cuda_device: int = 0,
):
    import torch.backends.cudnn as cudnn
    from models.FedMobileModel import MyMMModel

    if str(miss_modality) == "none":
        miss_modal = []
    elif str(miss_modality) == "image":
        miss_modal = [1]
    else:
        miss_modal = [2]

    model = MyMMModel(
        int(num_class),
        miss_modal,
        float(miss_rate),
        img_dim=int(img_dim),
        txt_dim=int(txt_dim),
        enc_hidden_dim=int(enc_hidden_dim),
        enc_out_dim=int(enc_out_dim),
        dropout=float(enc_dropout),
    )
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    if torch.cuda.is_available():
        model = model.cuda(int(cuda_device))
        criterion = criterion.cuda(int(cuda_device))
        cudnn.benchmark = True
    return model, criterion


def fedmobile_set_gen_model_classification(
    model,
    *,
    num_class: int,
    enc_out_dim: int,
    gen_norm: str = "ln",
    cuda_device: int = 0,
):
    import torch.backends.cudnn as cudnn
    from models.FedMobileModel import Generator

    modality = getattr(model, "miss_modal", [])
    gen_model = Generator(
        modality,
        None,
        input_dim=int(num_class),
        latent_dim=int(enc_out_dim) * 2,
        gen_norm=str(gen_norm),
        cuda_device=int(cuda_device),
    )
    if torch.cuda.is_available():
        gen_model = gen_model.cuda(int(cuda_device))
        cudnn.benchmark = True
    return gen_model


def fedmobile_gen_yr(
    labels: torch.Tensor,
    stage: str,
    *,
    num_class: int,
    gen_label_mode_train: str = "true",
    gen_label_mode_eval: str = "true",
) -> torch.Tensor:
    mode = str(gen_label_mode_train) if str(stage) == "train" else str(gen_label_mode_eval)
    if mode == "true":
        return labels.view(-1).to(dtype=torch.long)
    return torch.randint(
        low=0,
        high=int(num_class),
        size=labels.view(-1).shape,
        device=labels.device,
        dtype=torch.long,
    )
