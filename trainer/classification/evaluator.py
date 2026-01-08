import torch
from torch.utils.data import DataLoader
from typing import Dict

from models.model import GlobalModel
from trainer.fedavg import load_state_dict


# ==============================
# 10) Evaluation (no label leakage)
# ==============================
@torch.no_grad()
def evaluate_modes(
    global_state: Dict[str, torch.Tensor],
    loader: DataLoader,
    proto_bank: torch.Tensor,
    proto_class_id: torch.Tensor,
    dim_img: int,
    dim_txt: int,
    num_classes: int,
    device: str,
    use_label_aware_test: bool = True,
    # model hyperparams
    hidden_dim: int = 1024,
    topk: int = 8,
    num_heads: int = 8,
    attn_dropout: float = 0.1,
    enc_hidden: int = 1024,
    enc_out_dim_same_as_input: bool = True,
):
    model = GlobalModel(
        dim_img,
        dim_txt,
        num_classes,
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
    proto_class_id = proto_class_id.to(device)

    total = 0
    correct_oracle = 0
    correct_recon = 0
    correct_mixed = 0

    for batch in loader:
        img = batch["img"].to(device)
        txt = batch["txt"].to(device)
        y = batch["label"].to(device)
        has_text = batch["has_text"].to(device).float()
        has_label = batch["has_label"].to(device).float()

        #
        # if labels are not available at test time, set has_label=0 here
        recon_txt, _, _ = model.recon(
            img,
            proto_bank,
            proto_class_id,
            label=y,
            has_label=has_label,
            use_label_aware=use_label_aware_test,
        )

        # Oracle-Text
        logits_oracle = model.clf(img, txt)
        pred_oracle = torch.argmax(logits_oracle, dim=-1)
        correct_oracle += (pred_oracle == y).sum().item()

        # Recon-Text
        logits_recon = model.clf(img, recon_txt)
        pred_recon = torch.argmax(logits_recon, dim=-1)
        correct_recon += (pred_recon == y).sum().item()

        # Mixed-Text
        txt_in = torch.where(has_text.view(-1, 1).bool(), txt, recon_txt)
        logits_mixed = model.clf(img, txt_in)
        pred_mixed = torch.argmax(logits_mixed, dim=-1)
        correct_mixed += (pred_mixed == y).sum().item()

        total += y.size(0)

    return {
        "oracle": correct_oracle / max(total, 1),
        "recon": correct_recon / max(total, 1),
        "mixed": correct_mixed / max(total, 1),
    }









