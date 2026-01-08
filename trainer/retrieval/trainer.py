import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, Tuple

from models.model import GlobalRetrievalModel
from trainer.fedavg import get_state_dict_cpu, load_state_dict


def kl_logits(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float = 2.0) -> torch.Tensor:
    """
    KL( softmax(teacher/T) || softmax(student/T) ), teacher detached outside
    """
    logP = F.log_softmax(student_logits / T, dim=-1)
    Q = F.softmax(teacher_logits / T, dim=-1)
    return F.kl_div(logP, Q, reduction="batchmean") * (T * T)


def info_nce_text_to_image(query_txt: torch.Tensor, img: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """
    batch 内 text->image 对比检索：
      - 正样本：同一条样本的 image
      - 负样本：batch 内其他 image
    """
    q = F.normalize(query_txt, dim=-1)
    v = F.normalize(img, dim=-1)
    logits = (q @ v.t()) / temperature  # [B,B]
    targets = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, targets)


def local_update_e2e_retrieval(
    global_state: Dict[str, torch.Tensor],
    loader: DataLoader,
    proto_bank: torch.Tensor,
    dim_img: int,
    dim_txt: int,
    lr: float,
    local_epochs: int,
    device: str,
    log_interval: int = 100,
    # prototypes / model
    hidden_dim: int = 1024,
    topk: int = 8,
    num_heads: int = 8,
    attn_dropout: float = 0.1,
    enc_hidden: int = 1024,
    enc_out_dim_same_as_input: bool = True,
    # losses
    w_sup_mse: float = 1.0,
    w_sup_cos: float = 1.0,
    prior_weight_text_avail: float = 0.2,
    prior_weight_text_miss: float = 0.5,
    use_logit_kd: bool = True,
    kd_t: float = 2.0,
    lambda_kd: float = 2.0,
    use_retr_loss: bool = False,
    retr_t: float = 0.07,
    lambda_retr: float = 1.0,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """
    retrieval end-to-end local training with:
      - recon loss: paired MSE+cos + proto prior(all)
      - retrieval loss: batch 内 text->image InfoNCE（用 recon text 做 query）
      - KD: paired samples only, teacher uses true text similarity distribution, student uses recon text
    """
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

    proto_bank = proto_bank.to(device)
    proto_class_id_dummy = torch.zeros(proto_bank.size(0), dtype=torch.long, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    num_samples = 0
    step = 0

    for _ in range(local_epochs):
        for batch in loader:
            img = batch["img"].to(device)
            txt = batch["txt"].to(device)
            has_text = batch["has_text"].to(device).float()

            recon_txt, t_base, proto_fused = model.recon(
                img, proto_bank, proto_class_id_dummy, label=None, has_label=None, use_label_aware=False
            )

            # ---- (1) reconstruction supervised on paired only ----
            loss_sup = torch.tensor(0.0, device=device)
            if has_text.sum() > 0:
                mse = ((recon_txt - txt) ** 2).mean(dim=-1)
                loss_mse = (mse * has_text).sum() / (has_text.sum() + 1e-8)

                cos = torch.sum(recon_txt * txt, dim=-1)
                loss_cos = ((1 - cos) * has_text).sum() / (has_text.sum() + 1e-8)
                loss_sup = w_sup_mse * loss_mse + w_sup_cos * loss_cos

            # ---- (2) prototype prior on all samples (anchor base) ----
            cos_rp = torch.sum(t_base * proto_fused, dim=-1)
            prior = 1 - cos_rp
            w = torch.where(
                has_text > 0.5,
                torch.full_like(prior, prior_weight_text_avail),
                torch.full_like(prior, prior_weight_text_miss),
            )
            loss_prior = (w * prior).mean()

            # ---- (3) retrieval loss (all samples): recon text -> image ----
            loss_retr = torch.tensor(0.0, device=device)
            if use_retr_loss and img.size(0) > 1:
                loss_retr = info_nce_text_to_image(recon_txt, img, temperature=retr_t)

            # ---- (4) KD on similarity distribution (paired only; no label needed) ----
            loss_kd = torch.tensor(0.0, device=device)
            if use_logit_kd and has_text.sum() > 0:
                mask = has_text > 0.5
                if mask.sum() > 0:
                    img_norm = F.normalize(img, dim=-1)
                    logits_true = (F.normalize(txt, dim=-1) @ img_norm.t()).detach()
                    logits_recon = F.normalize(recon_txt, dim=-1) @ img_norm.t()
                    loss_kd = kl_logits(logits_recon[mask], logits_true[mask], T=kd_t)

            loss = loss_sup + loss_prior + (lambda_retr * loss_retr) + (lambda_kd * loss_kd)

            opt.zero_grad()
            loss.backward()
            opt.step()

            num_samples += img.size(0)
            step += 1
            if step % log_interval == 0:
                print(
                    f"[Local E2E-Retr] step={step} loss={loss.item():.4f} "
                    f"(sup={loss_sup.item():.4f}, prior={loss_prior.item():.4f}, retr={loss_retr.item():.4f}, kd={loss_kd.item():.4f})"
                )

    return get_state_dict_cpu(model), num_samples



