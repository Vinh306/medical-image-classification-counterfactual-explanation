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
    def __init__(self, dim, dropout=0.1, block_ratio=1.0):
        super().__init__()
        mid_dim = max(1, int(round(dim * float(block_ratio))))
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.SiLU(),
            nn.Linear(mid_dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)


class DualHeadGradientAgent(nn.Module):
    """ResMLP 2 đầu: dự đoán đồng thời logits(s) và trực tiếp vector gradient g_hat(s, c) không cần đạo hàm bậc 2."""

    def __init__(
        self,
        style_dim,
        num_classes,
        feat_dim=1024,
        hidden_dim=384,
        depth=2,
        dropout=0.0,
        head_depth=1,
        proj_rank=192,
        block_ratio=0.5,
    ):
        super().__init__()
        self.head_depth = int(head_depth)
        self.register_buffer("s_mean", torch.zeros(style_dim))
        self.register_buffer("s_scale", torch.ones(style_dim))
        self.register_buffer("active_mask", torch.ones(style_dim))

        use_low_rank = proj_rank is not None and int(proj_rank) > 0
        if use_low_rank:
            r = int(proj_rank)
            self.in_proj = nn.Sequential(
                nn.Linear(style_dim, r),
                nn.LayerNorm(r),
                nn.SiLU(),
                nn.Linear(r, hidden_dim),
            )
        else:
            self.in_proj = nn.Linear(style_dim, hidden_dim)

        self.blocks = nn.ModuleList(
            [ResBlock1D(hidden_dim, dropout, block_ratio=block_ratio) for _ in range(depth)]
        )
        self.out_norm = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU())

        self.feat_head = nn.Linear(hidden_dim, feat_dim)
        if self.head_depth <= 1:
            self.head = nn.Linear(hidden_dim, num_classes)
        else:
            layers = [ResBlock1D(hidden_dim, dropout, block_ratio=block_ratio) for _ in range(self.head_depth - 1)]
            layers.extend([nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, num_classes)])
            self.head = nn.Sequential(*layers)
        self.bb_head = nn.Linear(feat_dim, num_classes)
        self.bb_head.requires_grad_(False)

        self.class_emb = nn.Embedding(num_classes, hidden_dim)
        grad_mid = int(proj_rank) if use_low_rank else hidden_dim
        self.grad_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, grad_mid),
            nn.LayerNorm(grad_mid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(grad_mid, style_dim),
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
        w = self.in_proj[0].weight if isinstance(self.in_proj, nn.Sequential) else self.in_proj.weight
        return w.abs().mean()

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
    arch = ck.get("arch", "dual_resmlp")
    if arch != "dual_resmlp":
        raise ValueError(f"Chỉ hỗ trợ kiến trúc 'dual_resmlp', nhận được arch='{arch}'.")
    agent = DualHeadGradientAgent(
        style_dim=ck["style_dim"],
        num_classes=ck["num_classes"],
        feat_dim=ck.get("feat_dim", 1024),
        hidden_dim=ck.get("bottleneck_dim", 1024),
        depth=ck.get("bottleneck_depth", 3),
        dropout=ck.get("dropout", 0.0),
        head_depth=ck.get("head_depth", 1),
        proj_rank=ck.get("proj_rank", None),
        block_ratio=ck.get("block_ratio", 1.0),
    ).to(device).eval()
    agent.load_state_dict(dict(ck["agent"]))
    agent.requires_grad_(False)
    return agent
