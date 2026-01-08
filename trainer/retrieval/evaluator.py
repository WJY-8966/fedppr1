import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict

from models.model import GlobalRetrievalModel
from trainer.fedavg import load_state_dict


@torch.no_grad()
def recall_at_k(
    query_emb: torch.Tensor,
    item_emb: torch.Tensor,
    k: int = 10,
    batch_size: int = 1024,
) -> float:
    query_emb = F.normalize(query_emb, dim=-1)
    item_emb = F.normalize(item_emb, dim=-1)
    n = query_emb.size(0)
    correct = 0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        q = query_emb[start:end]  # [B, D]
        sim = q @ item_emb.t()  # [B, N]
        _, topk_idx = torch.topk(sim, k=min(k, item_emb.size(0)), dim=-1)
        gt_idx = torch.arange(start, end, device=query_emb.device).unsqueeze(-1)
        match = (topk_idx == gt_idx).any(dim=-1).float()
        correct += match.sum().item()
    return correct / max(n, 1)


@torch.no_grad()
def evaluate_retrieval_modes(
    global_state: Dict[str, torch.Tensor],
    loader: DataLoader,
    proto_bank: torch.Tensor,
    dim_img: int,
    dim_txt: int,
    device: str,
    # model hyperparams
    hidden_dim: int = 1024,
    topk: int = 8,
    num_heads: int = 8,
    attn_dropout: float = 0.1,
    enc_hidden: int = 1024,
    enc_out_dim_same_as_input: bool = True,
):
    model = GlobalRetrievalModel(
        dim_img=dim_img,
        dim_txt=dim_txt,
        hidden_dim=hidden_dim,
        topk=topk,
        num_heads=num_heads,
        attn_dropout=attn_dropout,
        enc_hidden=enc_hidden,
        enc_out_dim_same_as_input=enc_out_dim_same_as_input,
    ).to(device)
    load_state_dict(model, global_state)
    model.eval()
    proto_bank = proto_bank.to(device)
    proto_class_id_dummy = torch.zeros(proto_bank.size(0), dtype=torch.long, device=device)

    all_img = []
    all_txt_true = []
    all_txt_recon = []
    all_txt_mixed = []

    for batch in loader:
        img = batch["img"].to(device)
        txt = batch["txt"].to(device)
        has_text = batch["has_text"].to(device).float()

        recon_txt, _, _ = model.recon(
            img, proto_bank, proto_class_id_dummy, label=None, has_label=None, use_label_aware=False
        )

        txt_mixed = torch.where(has_text.view(-1, 1).bool(), txt, recon_txt)
        all_img.append(img.detach().cpu())
        all_txt_true.append(txt.detach().cpu())
        all_txt_recon.append(recon_txt.detach().cpu())
        all_txt_mixed.append(txt_mixed.detach().cpu())

    all_img = torch.cat(all_img, dim=0)
    all_txt_true = torch.cat(all_txt_true, dim=0)
    all_txt_recon = torch.cat(all_txt_recon, dim=0)
    all_txt_mixed = torch.cat(all_txt_mixed, dim=0)

    return {
        "oracle_r1": recall_at_k(all_txt_true, all_img, k=1),
        "oracle_r5": recall_at_k(all_txt_true, all_img, k=5),
        "oracle_r10": recall_at_k(all_txt_true, all_img, k=10),
        "recon_r1": recall_at_k(all_txt_recon, all_img, k=1),
        "recon_r5": recall_at_k(all_txt_recon, all_img, k=5),
        "recon_r10": recall_at_k(all_txt_recon, all_img, k=10),
        "mixed_r1": recall_at_k(all_txt_mixed, all_img, k=1),
        "mixed_r5": recall_at_k(all_txt_mixed, all_img, k=5),
        "mixed_r10": recall_at_k(all_txt_mixed, all_img, k=10),
    }










