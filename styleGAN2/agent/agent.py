import torch
import torch.nn as nn
import torch.nn.functional as F

from ..encoder import Encoder
from ..generator import Generator


def load_ge_from_checkpoint(ckpt_path, device, use_ema = True):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck["args"]
    common = dict(
        channel_base=a["channel_base"],
        channel_max=a["channel_max"],
        num_fp16_res=a["num_fp16_res"],
    )
    G = Generator(
        img_res=a["img_res"],
        img_channels=a["img_channels"],
        mapping_layers=a["map_layers"],
        fused_modconv="inference_only",
        **common,
    ).to(device).eval().requires_grad_(False)
    E = Encoder(
        img_res=a["img_res"],
        img_channels=a["img_channels"],
        num_ws=G.num_ws,
        **common,
    ).to(device).eval().requires_grad_(False)
    g_key = "G_ema" if use_ema and "G_ema" in ck else "G"
    e_key = "E_ema" if use_ema and "E_ema" in ck else "E"
    G.load_state_dict(ck[g_key])
    E.load_state_dict(ck[e_key])
    return G, E, a


# khóa các tầng thô
def build_layer_mask(synthesis_net, min_res=32, device="cuda"):
    masks = []
    for layer, is_rgb, dim in zip(
        synthesis_net.style_layers, synthesis_net.is_rgb, synthesis_net.style_dims
    ):
        if is_rgb:
            continue
        val = 1.0 if layer.res >= min_res else 0.0
        masks.append(torch.full((dim,), val, device=device))
    return torch.cat(masks, dim=0)


class ResBlock1D(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)


class StyleSpaceAgent(nn.Module):
    def __init__(self, style_dim, num_classes, hidden_dim=1024, num_blocks=2, dropout=0.1):
        super().__init__()
        self.register_buffer("s_mean", torch.zeros(style_dim))
        self.register_buffer("s_std", torch.ones(style_dim))
        self.in_proj = nn.Linear(style_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock1D(hidden_dim, dropout) for _ in range(num_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def set_stats(self, mean, std):
        self.s_mean.copy_(mean)
        self.s_std.copy_(std.clamp_min(1e-6))

    def forward(self, s):
        x = (s - self.s_mean) / self.s_std
        x = self.in_proj(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)


class SparseFeatureAgent(nn.Module):
    def __init__(self, style_dim, num_classes, feat_dim=1024, bottleneck_dim=256, dropout=0.1, softplus_beta=5.0,
                 use_cap=False, bottleneck_depth=1):
        super().__init__()
        self.register_buffer("s_mean", torch.zeros(style_dim))
        self.register_buffer("s_scale", torch.ones(style_dim))
        self.register_buffer("active_mask", torch.ones(style_dim))
        self.register_buffer("h_max", torch.ones(feat_dim))  # trần mềm cho từng chiều đặc trưng (khi use_cap)
        self.softplus_beta = softplus_beta
        self.use_cap = use_cap

        self.lin = nn.Linear(style_dim, feat_dim)
        # bottleneck_depth=1 cho state_dict giống hệt bản cũ (chỉ số lớp 0, 1, 4)
        layers = [nn.Linear(style_dim, bottleneck_dim), nn.LayerNorm(bottleneck_dim), nn.SiLU(), nn.Dropout(dropout)]
        for _ in range(bottleneck_depth - 1):
            layers += [nn.Linear(bottleneck_dim, bottleneck_dim), nn.LayerNorm(bottleneck_dim), nn.SiLU(), nn.Dropout(dropout)]
        layers += [nn.Linear(bottleneck_dim, feat_dim)]
        self.bottleneck = nn.Sequential(*layers)
        self.head = nn.Linear(feat_dim, num_classes)
        self.head.requires_grad_(False)

    def set_stats(self, mean, std, active_thresh=1e-2, min_scale=0.1):
        self.s_mean.copy_(mean)
        self.active_mask.copy_((std > active_thresh).float())
        self.s_scale.copy_(std.clamp_min(min_scale))

    def set_h_cap(self, h_max):
        """Chặn mềm đặc trưng: h = h_max * tanh(softplus / h_max). Ngăn logit của agent phình vô hạn khi ngoại suy,
        trong khi đặc trưng DenseNet thật bão hòa."""
        self.h_max.copy_(h_max.clamp_min(1e-3))
        self.use_cap = True

    def set_frozen_head(self, classifier_layer):
        with torch.no_grad():
            self.head.weight.copy_(classifier_layer.weight)
            self.head.bias.copy_(classifier_layer.bias)
        self.head.requires_grad_(False)

    def l1_weight_penalty(self):
        return self.lin.weight.abs().mean() + self.bottleneck[0].weight.abs().mean()

    def forward_with_features(self, s):
        x = ((s - self.s_mean) / self.s_scale) * self.active_mask
        h_hat = F.softplus(self.lin(x) + self.bottleneck(x), beta=self.softplus_beta)
        if self.use_cap:
            h_hat = self.h_max * torch.tanh(h_hat / self.h_max)
        logits = self.head(h_hat)
        return logits, h_hat

    def forward(self, s):
        logits, _ = self.forward_with_features(s)
        return logits


class DualHeadGradientAgent(nn.Module):
    """ResMLP 2 đầu: dự đoán đồng thời logits(s) và trực tiếp vector gradient g_hat(s, c) không cần đạo hàm bậc 2."""

    def __init__(self, style_dim, num_classes, feat_dim=1024, hidden_dim=1024, depth=3, dropout=0.0):
        super().__init__()
        self.register_buffer("s_mean", torch.zeros(style_dim))
        self.register_buffer("s_scale", torch.ones(style_dim))
        self.register_buffer("active_mask", torch.ones(style_dim))

        self.in_proj = nn.Linear(style_dim, hidden_dim)
        # Giữ nhánh head sắc nét (không bị dropout làm nhiễu), chỉ dùng dropout mạnh cho grad_mlp
        self.blocks = nn.ModuleList([ResBlock1D(hidden_dim, dropout=0.0) for _ in range(depth)])
        self.out_norm = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU())

        self.feat_head = nn.Linear(hidden_dim, feat_dim)
        self.head = nn.Linear(hidden_dim, num_classes)
        self.bb_head = nn.Linear(feat_dim, num_classes)
        self.bb_head.requires_grad_(False)

        self.class_emb = nn.Embedding(num_classes, hidden_dim)
        self.grad_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, style_dim),
        )

    def set_stats(self, mean, std, active_thresh=1e-2, min_scale=0.1):
        self.s_mean.copy_(mean)
        self.active_mask.copy_((std > active_thresh).float())
        self.s_scale.copy_(std.clamp_min(min_scale))

    def set_frozen_head(self, classifier_layer):
        with torch.no_grad():
            self.bb_head.weight.copy_(classifier_layer.weight)
            self.bb_head.bias.copy_(classifier_layer.bias)
        self.bb_head.requires_grad_(False)

    def l1_weight_penalty(self):
        return self.in_proj.weight.abs().mean()

    def _encode(self, s):
        x = ((s - self.s_mean) / self.s_scale) * self.active_mask
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)

    def forward_with_features(self, s):
        h = self._encode(s)
        return self.head(h), self.feat_head(h)

    def forward(self, s):
        return self.head(self._encode(s))

    def predict_grad(self, s, c):
        h = self._encode(s)
        if isinstance(c, int):
            c = torch.full((len(s),), c, dtype=torch.long, device=s.device)
        return self.grad_mlp(h + self.class_emb(c))


def agent_grad(agent, s, c):
    """Lấy gradient theo s của lớp c: dùng predict_grad trực tiếp nếu có, ngược lại dùng autograd."""
    if hasattr(agent, "predict_grad"):
        return agent.predict_grad(s, c)
    with torch.enable_grad():
        s_req = s.detach().requires_grad_(True)
        idx = torch.arange(len(s_req), device=s_req.device)
        return torch.autograd.grad(agent(s_req)[idx, c].sum(), s_req)[0]


def extract_blackbox_features_and_logits(blackbox, imgs_m11):
    x = blackbox._prep(imgs_m11)
    feats = F.relu(blackbox.net.features(x))
    h = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
    logits = blackbox.net.classifier(h)
    return h, logits


def load_agent_from_checkpoint(ck, device):
    arch = ck.get("arch", "resmlp")
    if arch == "dual_resmlp":
        agent = DualHeadGradientAgent(
            style_dim=ck["style_dim"],
            num_classes=ck["num_classes"],
            feat_dim=ck.get("feat_dim", 1024),
            hidden_dim=ck.get("bottleneck_dim", 1024),
            depth=ck.get("bottleneck_depth", 3),
            dropout=ck.get("dropout", 0.0),
        ).to(device).eval()
    elif arch == "sparse_feature":
        agent = SparseFeatureAgent(
            style_dim=ck["style_dim"],
            num_classes=ck["num_classes"],
            feat_dim=ck.get("feat_dim", 1024),
            bottleneck_dim=ck.get("bottleneck_dim", 256),
            softplus_beta=ck.get("softplus_beta", 5.0),
            use_cap=ck.get("use_cap", False),
            bottleneck_depth=ck.get("bottleneck_depth", 1),
        ).to(device).eval()
    else:
        agent = StyleSpaceAgent(ck["style_dim"], ck["num_classes"]).to(device).eval()
    sd = dict(ck["agent"])
    if hasattr(agent, "h_max") and "h_max" not in sd:  # checkpoint cũ chưa có trần đặc trưng
        sd["h_max"] = agent.h_max.detach().cpu().clone()
    agent.load_state_dict(sd)
    agent.requires_grad_(False)
    return agent
