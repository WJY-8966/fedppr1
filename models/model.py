import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class Encoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(hidden_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class RetrievalAugCrossAttnResidual(nn.Module):
    """
    - img -> encoder -> z_obs
    - z_obs -> t_base (txt space)
    - retrieve topK protos (optionally label-aware)
    - cross-attn fuse -> proto_fused
    - residual refine -> recon
    """

    def __init__(
        self,
        dim_img: int,
        dim_txt: int,
        hidden_dim: int = 1024,
        topk: int = 8,
        num_heads: int = 8,
        attn_dropout: float = 0.1,
        enc_hidden: int = 1024,
        enc_out_dim_same_as_input: bool = True,
        # retrieval.py compatibility: use raw img to build t_base
        base_on_raw_img: bool = False,
    ):
        super().__init__()
        self.topk = topk
        self.base_on_raw_img = base_on_raw_img
        out_dim = dim_img if enc_out_dim_same_as_input else dim_txt
        self.obs_encoder = Encoder(dim_img, enc_hidden, out_dim)
        self.img_to_txt = nn.Linear(out_dim, dim_txt)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim_txt, num_heads=num_heads, dropout=attn_dropout, batch_first=True
        )
        self.attn_ln = nn.LayerNorm(dim_txt)

        self.fusion = nn.Sequential(
            nn.Linear(dim_txt * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim_txt),
        )

    def forward(
        self,
        img: torch.Tensor,
        proto_bank: torch.Tensor,
        proto_class_id: torch.Tensor,
        label: Optional[torch.Tensor] = None,
        has_label: Optional[torch.Tensor] = None,
        use_label_aware: bool = False,
    ):
        z_obs = self.obs_encoder(img)
        z_obs = F.normalize(z_obs, dim=-1)

        if self.base_on_raw_img:
            t_base = F.normalize(self.img_to_txt(img), dim=-1)
        else:
            t_base = F.normalize(self.img_to_txt(z_obs), dim=-1)  # [B,D]
        proto_bank_norm = F.normalize(proto_bank, dim=-1)

        sim = t_base @ proto_bank_norm.t()  # [B,P]

        if use_label_aware and (label is not None) and (has_label is not None):
            hl = has_label.view(-1, 1).bool()
            cid = proto_class_id.view(1, -1).to(sim.device)
            lbl = label.view(-1, 1)
            allow = cid == lbl
            mask = torch.where(hl, allow, torch.ones_like(allow, dtype=torch.bool))
            sim = torch.where(mask, sim, torch.full_like(sim, -1e9))

        k = min(self.topk, proto_bank_norm.size(0))
        _, topi = torch.topk(sim, k=k, dim=-1)  # [B,K]
        selected = proto_bank_norm[topi]  # [B,K,D]

        q = t_base.unsqueeze(1)  # [B,1,D]
        attn_out, _ = self.cross_attn(q, selected, selected)
        proto_fused = self.attn_ln(attn_out.squeeze(1))
        proto_fused = F.normalize(proto_fused, dim=-1)

        delta = self.fusion(torch.cat([t_base, proto_fused], dim=-1))
        recon = F.normalize(t_base + delta, dim=-1)

        return recon, t_base, proto_fused


class ClassifierConcat(nn.Module):
    def __init__(self, dim_img: int, dim_txt: int, num_classes: int, hidden: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_img + dim_txt, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([img, txt], dim=-1))


class GlobalModel(nn.Module):
    def __init__(
        self,
        dim_img: int,
        dim_txt: int,
        num_classes: int,
        hidden_dim: int = 1024,
        topk: int = 8,
        num_heads: int = 8,
        attn_dropout: float = 0.1,
        enc_hidden: int = 1024,
        enc_out_dim_same_as_input: bool = True,
    ):
        super().__init__()
        self.recon = RetrievalAugCrossAttnResidual(
            dim_img=dim_img,
            dim_txt=dim_txt,
            hidden_dim=hidden_dim,
            topk=topk,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            enc_hidden=enc_hidden,
            enc_out_dim_same_as_input=enc_out_dim_same_as_input,
        )
        self.clf = ClassifierConcat(
            dim_img=dim_img, dim_txt=dim_txt, num_classes=num_classes, hidden=hidden_dim
        )

    def forward(self):
        raise NotImplementedError


class GlobalRetrievalModel(nn.Module):
    def __init__(
        self,
        dim_img: int,
        dim_txt: int,
        hidden_dim: int = 1024,
        topk: int = 8,
        num_heads: int = 8,
        attn_dropout: float = 0.1,
        enc_hidden: int = 1024,
        enc_out_dim_same_as_input: bool = True,
    ):
        super().__init__()
        self.recon = RetrievalAugCrossAttnResidual(
            dim_img=dim_img,
            dim_txt=dim_txt,
            hidden_dim=hidden_dim,
            topk=topk,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
            enc_hidden=enc_hidden,
            enc_out_dim_same_as_input=enc_out_dim_same_as_input,
            base_on_raw_img=True,
        )
        # retrieval task does not require classifier head
        self.clf = None

    def forward(self):
        raise NotImplementedError

