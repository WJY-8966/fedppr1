import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, Tuple

from models.model import GlobalModel
from trainer.fedavg import get_state_dict_cpu, load_state_dict


def kl_logits(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float = 2.0) -> torch.Tensor:
    """
    KL( softmax(teacher/T) || softmax(student/T) ), teacher detached outside
    """
    logP = F.log_softmax(student_logits / T, dim=-1)
    Q = F.softmax(teacher_logits / T, dim=-1)
    return F.kl_div(logP, Q, reduction="batchmean") * (T * T)


def local_update_e2e(
    global_state: Dict[str, torch.Tensor],
    loader: DataLoader,
    proto_bank: torch.Tensor,
    proto_class_id: torch.Tensor,
    dim_img: int,
    dim_txt: int,
    num_classes: int,
    lr: float,
    local_epochs: int,
    device: str,
    log_interval: int = 100,
    # model hyperparams
    hidden_dim: int = 1024,
    topk: int = 8,
    num_heads: int = 8,
    attn_dropout: float = 0.1,
    enc_hidden: int = 1024,
    enc_out_dim_same_as_input: bool = True,
    # training hyperparams
    w_sup_mse: float = 1.0,
    w_sup_cos: float = 1.0,
    prior_weight_text_avail: float = 0.2,
    prior_weight_text_miss: float = 0.5,
    use_label_aware_train: bool = True,
    use_logit_kd: bool = True,
    kd_t: float = 2.0,
    lambda_kd: float = 2.0,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """
    end-to-end local training with:
      - recon loss: paired MSE+cos + proto prior(all)
      - cls loss: only labeled samples, input uses (true if avail else recon)
      - logit KD: for paired samples only, teacher uses true text, student uses recon text
        * distillation does NOT require label
    """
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

    proto_bank = proto_bank.to(device)
    proto_class_id = proto_class_id.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss(reduction="none")

    model.train()
    num_samples = 0
    step = 0

    for _ in range(local_epochs):
        for batch in loader:
            img = batch["img"].to(device)
            txt = batch["txt"].to(device)
            y = batch["label"].to(device)
            has_text = batch["has_text"].to(device).float()
            has_label = batch["has_label"].to(device).float()

            recon_txt, t_base, proto_fused = model.recon(
                img,
                proto_bank,
                proto_class_id,
                label=y,
                has_label=has_label,
                use_label_aware=use_label_aware_train,
            )

            # ---- (1) reconstruction supervised on paired only ----
            loss_sup = torch.tensor(0.0, device=device)
            if has_text.sum() > 0:
                mse = ((recon_txt - txt) ** 2).mean(dim=-1)
                loss_mse = (mse * has_text).sum() / (has_text.sum() + 1e-8)

                cos = torch.sum(recon_txt * txt, dim=-1)
                loss_cos = ((1 - cos) * has_text).sum() / (has_text.sum() + 1e-8)
                loss_sup = w_sup_mse * loss_mse + w_sup_cos * loss_cos

            # ---- (2) prototype prior on all samples (anchor recon) ----
            cos_rp = torch.sum(recon_txt * proto_fused, dim=-1)
            prior = 1 - cos_rp
            w = torch.where(
                has_text > 0.5,
                torch.full_like(prior, prior_weight_text_avail),
                torch.full_like(prior, prior_weight_text_miss),
            )
            loss_prior = (w * prior).mean()

            # ---- (3) classification loss (only labeled) ----
            # mixed text input
            txt_in = torch.where(has_text.view(-1, 1).bool(), txt, recon_txt)
            logits_mixed = model.clf(img, txt_in)
            loss_per = ce(logits_mixed, y)
            loss_cls = torch.tensor(0.0, device=device)
            if has_label.sum() > 0:
                loss_cls = (loss_per * has_label).sum() / (has_label.sum() + 1e-8)

            # ---- (4) logit distillation (paired only; no label needed) ----
            loss_kd = torch.tensor(0.0, device=device)
            if use_logit_kd and has_text.sum() > 0:
                # teacher logits (true text) - detach
                logits_true = model.clf(img, txt).detach()
                # student logits (recon text)
                logits_recon = model.clf(img, recon_txt)
                # only on paired samples
                mask = has_text > 0.5
                if mask.sum() > 0:
                    loss_kd = kl_logits(logits_recon[mask], logits_true[mask], T=kd_t)

            loss = loss_sup + loss_prior + loss_cls + lambda_kd * loss_kd

            opt.zero_grad()
            loss.backward()
            opt.step()

            num_samples += img.size(0)
            step += 1
            if step % log_interval == 0:
                print(
                    f"[Local E2E] step={step} loss={loss.item():.4f} "
                    f"(sup={loss_sup.item():.4f}, prior={loss_prior.item():.4f}, cls={loss_cls.item():.4f}, kd={loss_kd.item():.4f})"
                )

    return get_state_dict_cpu(model), num_samples









