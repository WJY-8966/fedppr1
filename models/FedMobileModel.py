import torch
import torch.nn as nn
import torch.nn.functional as F


class SafeBatchNorm1d(nn.BatchNorm1d):
    """
    BatchNorm1d that won't crash when batch size == 1 in training mode.

    PyTorch raises:
      ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, C])
    when training BN with N=1. In this case we fall back to using running
    statistics (i.e., BN eval behavior) for this forward pass.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if self.training and input.dim() >= 2 and input.size(0) == 1:
            return F.batch_norm(
                input,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                momentum=self.momentum,
                eps=self.eps,
            )
        return super().forward(input)


def _norm1d(dim: int, norm: str) -> nn.Module:
    """
    Return a normalization layer for (N, dim) tensors.
    - 'bn': BatchNorm1d (can be sensitive in federated settings due to client-specific stats)
    - 'ln': LayerNorm (often more stable for non-IID / FL)
    """
    norm = (norm or "bn").lower()
    if norm == "bn":
        return SafeBatchNorm1d(dim)
    if norm == "ln":
        return nn.LayerNorm(dim)
    raise ValueError(f"unsupported norm: {norm}")


class Encoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, norm: str = "bn"):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            _norm1d(hidden_dim, norm),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(hidden_dim, out_dim),
            _norm1d(out_dim, norm),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class MyMMModel(nn.Module):
    """Model for human-activity-recognition / multimodal classification (image+text embeddings)."""

    def __init__(
        self,
        num_classes,
        miss_modal,
        miss_rate,
        img_dim: int,
        txt_dim: int,
        enc_hidden_dim: int = 1024,
        enc_out_dim: int = 1024,
        dropout: float = 0.15,
        norm: str = "bn",
    ):
        super().__init__()
        self.modality = "all"
        self.miss_modal = miss_modal
        self.miss_rate = miss_rate

        if img_dim <= 0 or txt_dim <= 0:
            raise ValueError(f"img_dim/txt_dim must be > 0, got {img_dim}/{txt_dim}")
        if enc_hidden_dim <= 0 or enc_out_dim <= 0:
            raise ValueError(f"enc_hidden_dim/enc_out_dim must be > 0, got {enc_hidden_dim}/{enc_out_dim}")

        self.encoder = nn.Module()
        self.encoder.encoder_1 = Encoder(img_dim, enc_hidden_dim, enc_out_dim, norm=norm)
        self.encoder.encoder_2 = Encoder(txt_dim, enc_hidden_dim, enc_out_dim, norm=norm)

        self.classifier = nn.Sequential(
            nn.Linear(enc_out_dim * 2, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x1, x2, latent=False, pad=None):
        if latent:
            feature = x1
        elif pad == 1:
            feature = torch.cat((x1[:, :256], x2), dim=1)
        elif pad == 2:
            feature = torch.cat((x1, x2[:, 256:]), dim=1)
        else:
            feature_1 = self.encoder.encoder_1(x1)
            feature_2 = self.encoder.encoder_2(x2)
            feature = torch.cat((feature_1, feature_2), dim=1)

        output = self.classifier(feature)
        return output, feature


class DivLoss(nn.Module):
    """
    Diversity loss for improving the performance.
    """

    def __init__(self):
        super().__init__()

    def forward2(self, noises, layer):
        if len(layer.shape) > 2:
            layer = layer.view((layer.size(0), -1))
        chunk_size = layer.size(0) // 2

        eps1, eps2 = torch.split(noises, chunk_size, dim=0)
        chunk1, chunk2 = torch.split(layer, chunk_size, dim=0)
        lz = torch.mean(torch.abs(chunk1 - chunk2)) / torch.mean(torch.abs(eps1 - eps2))
        eps = 1 * 1e-5
        diversity_loss = 1 / (lz + eps)
        return diversity_loss

    def forward(self, noises, layer):
        if len(layer.shape) > 2:
            layer = layer.view((layer.size(0), -1))
        chunk_size = layer.size(0) // 2

        eps1, eps2 = torch.split(noises, chunk_size, dim=0)
        chunk1, chunk2 = torch.split(layer, chunk_size, dim=0)
        lz = torch.mean(torch.abs(chunk1 - chunk2)) / torch.mean(torch.abs(eps1 - eps2))
        eps = 1 * 1e-5
        diversity_loss = 1 / (lz + eps)
        return diversity_loss


class DiversityLoss(nn.Module):
    """
    Diversity loss for improving the performance.
    """

    def __init__(self, metric):
        super().__init__()
        self.metric = metric
        self.cosine = nn.CosineSimilarity(dim=2)

    def compute_distance(self, tensor1, tensor2, metric):
        if metric == "l1":
            return torch.abs(tensor1 - tensor2).mean(dim=(2,))
        elif metric == "l2":
            return torch.pow(tensor1 - tensor2, 2).mean(dim=(2,))
        elif metric == "cosine":
            return 1 - self.cosine(tensor1, tensor2)
        else:
            raise ValueError(metric)

    def pairwise_distance(self, tensor, how):
        n_data = tensor.size(0)
        tensor1 = tensor.expand((n_data, n_data, tensor.size(1)))
        tensor2 = tensor.unsqueeze(dim=1)
        return self.compute_distance(tensor1, tensor2, how)

    def forward(self, noises, layer):
        if len(layer.shape) > 2:
            layer = layer.view((layer.size(0), -1))
        layer_dist = self.pairwise_distance(layer, how=self.metric)
        noise_dist = self.pairwise_distance(noises, how="l2")
        return torch.exp(torch.mean(-noise_dist * layer_dist))


class Generator(nn.Module):
    def __init__(
        self,
        modality,
        opt=None,
        input_dim=11,
        latent_dim=512,
        embedding=False,
        latent_layer_idx=-1,
        *,
        gen_norm: str = "ln",
        cuda_device: int = 0,
    ):
        super(Generator, self).__init__()
        self.embedding = embedding
        # Backward compatible:
        # - old code passes `opt` (expects opt.gen_norm, opt.cuda_device)
        # - new code can omit `opt` and pass gen_norm/cuda_device directly
        self.opt = opt
        self.gen_norm = str(getattr(opt, "gen_norm", gen_norm))
        self.cuda_device = int(getattr(opt, "cuda_device", cuda_device))
        self.latent_layer_idx = latent_layer_idx
        self.modality = modality
        self.hidden_dim, self.latent_dim, self.input_channel = 512, latent_dim, 1
        self.n_class = int(input_dim)
        self.noise_dim = int(input_dim)
        self.fc_configs = [self.noise_dim + self.n_class, self.hidden_dim]
        self.init_loss_fn()
        self.build_network()

    def get_number_of_parameters(self):
        pytorch_total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return pytorch_total_params

    def init_loss_fn(self):
        self.crossentropy_loss = nn.NLLLoss(reduce=False)
        self.diversity_loss = DiversityLoss(metric="l1")
        self.dist_loss = nn.MSELoss()

    def build_network(self):
        if self.embedding:
            self.embedding_layer = nn.Embedding(self.n_class, self.noise_dim)
        self.fc_layers = nn.ModuleList()
        for i in range(len(self.fc_configs) - 1):
            input_dim, out_dim = self.fc_configs[i], self.fc_configs[i + 1]
            fc = nn.Linear(input_dim, out_dim)
            bn = _norm1d(out_dim, self.gen_norm)
            act = nn.ReLU()
            self.fc_layers += [fc, bn, act]
        self.representation_layer = nn.Linear(self.fc_configs[-1], self.latent_dim)

    def forward(self, yr, latent_layer_idx=-1, verbose=True):
        device = torch.device(f"cuda:{self.cuda_device}") if torch.cuda.is_available() else yr.device
        yr = yr.view(-1).to(dtype=torch.long, device=device)
        result = {}
        batch_size = yr.shape[0]
        eps = torch.rand((batch_size, self.noise_dim), device=device)
        if verbose:
            result["eps"] = eps
        if self.embedding:
            y_input = self.embedding_layer(yr).to(device)
        else:
            y_input = torch.zeros((batch_size, self.n_class), device=device, dtype=torch.float32)
            y_input.scatter_(1, yr.view(-1, 1), 1.0)

        z = torch.cat((eps, y_input), dim=1)
        for layer in self.fc_layers:
            z = layer(z)
        z = self.representation_layer(z)
        result["output"] = z
        return result


class LabelGenRetrievalModel(torch.nn.Module):
    """label -> (pseudo txt embedding). Note: cannot do instance-level retrieval well."""

    def __init__(
        self,
        opt=None,
        *,
        enc_out_dim: int = None,
        num_class: int = None,
        gen_norm: str = "ln",
        cuda_device: int = 0,
    ):
        super().__init__()
        if opt is None:
            if enc_out_dim is None or num_class is None:
                raise ValueError("LabelGenRetrievalModel requires (enc_out_dim, num_class) when opt is None")
            d = int(enc_out_dim)
            n_cls = int(num_class)
        else:
            d = int(opt.enc_out_dim)
            n_cls = int(opt.num_class)
        self.d = d
        self.gen = Generator(modality=[], opt=opt, input_dim=n_cls, latent_dim=2 * d, gen_norm=gen_norm, cuda_device=cuda_device)

    def reconstruct_txt(self, img_emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        gen_out = self.gen(labels.view(-1).long())
        z = gen_out["output"]
        if z.dim() != 2 or z.size(1) < 2 * self.d:
            raise ValueError(
                f"Generator output has invalid shape {tuple(z.shape)}; expected [B, >= {2*self.d}]"
            )
        return z[:, self.d : self.d + self.d]


class Img2TxtRetrievalModel(torch.nn.Module):
    """image embedding -> reconstructed text embedding (MLP). This uses instance information and can improve recall."""

    def __init__(
        self,
        opt=None,
        *,
        img_emb_dim: int = None,
        enc_hidden_dim: int = 1024,
        enc_out_dim: int = None,
        enc_norm: str = "ln",
    ):
        super().__init__()
        if opt is None:
            if img_emb_dim is None or enc_out_dim is None:
                raise ValueError("Img2TxtRetrievalModel requires (img_emb_dim, enc_out_dim) when opt is None")
            d = int(enc_out_dim)
            img_d = int(img_emb_dim)
            hid = int(enc_hidden_dim)
            norm = str(enc_norm)
        else:
            d = int(opt.enc_out_dim)
            img_d = int(opt.img_emb_dim)
            hid = int(opt.enc_hidden_dim)
            norm = str(opt.enc_norm)
        self.img2txt = Encoder(img_d, hid, d, norm=norm)

    def reconstruct_txt(self, img_emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.img2txt(img_emb)


