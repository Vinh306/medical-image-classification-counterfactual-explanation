import torch
import torch.nn as nn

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