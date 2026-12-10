import torch
import torch.nn as nn

from .discriminator import make_trunk
from .layers import EqConv2d, EqLinear


class Encoder(nn.Module):
    def __init__(self, img_res=256, img_channels=1, num_ws=14, w_dim=512, channel_base=32768,
                 channel_max=512, conv_clamp=256, num_fp16_res=0):
        super().__init__()
        self.num_ws, self.w_dim = num_ws, w_dim
        self.trunk, c4 = make_trunk(img_res, img_channels, channel_base, channel_max, conv_clamp, num_fp16_res)
        self.conv = EqConv2d(c4, c4, 3, conv_clamp=conv_clamp)
        self.fc = EqLinear(c4 * 16, c4, act="lrelu")
        self.to_base = EqLinear(c4, w_dim)
        self.to_delta = EqLinear(c4, num_ws * w_dim)
        nn.init.zeros_(self.to_delta.weight)
        self.register_buffer("w_avg", torch.zeros(w_dim)) # nên gán bằng mapping.w_avg của generator

    def forward(self, img):
        f = self.fc(self.conv(self.trunk(img).float()).flatten(1))
        w_base = self.w_avg + self.to_base(f)
        delta = self.to_delta(f).reshape(-1, self.num_ws, self.w_dim)
        return w_base.unsqueeze(1) + delta, delta

    @staticmethod
    def delta_penalty(delta):
        return delta.square().mean()
