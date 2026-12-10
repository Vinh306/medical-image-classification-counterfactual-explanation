import numpy as np
import torch
import torch.nn as nn

from .layers import EqConv2d, EqLinear


class DBlock(nn.Module):
    def __init__(self, in_ch, out_ch, img_ch=1, first=False, conv_clamp=256, use_fp16=False):
        super().__init__()
        self.use_fp16 = use_fp16
        self.fromrgb = EqConv2d(img_ch, in_ch, 1, conv_clamp=conv_clamp) if first else None
        self.conv0 = EqConv2d(in_ch, in_ch, 3, conv_clamp=conv_clamp)
        self.conv1 = EqConv2d(in_ch, out_ch, 3, down=2, conv_clamp=conv_clamp)
        self.skip = EqConv2d(in_ch, out_ch, 1, act="linear", bias=False, down=2)

    def forward(self, x):
        x = x.to(torch.float16 if (self.use_fp16 and x.is_cuda) else torch.float32)
        if self.fromrgb is not None:
            x = self.fromrgb(x)
        y = self.skip(x, gain=np.sqrt(0.5))
        x = self.conv1(self.conv0(x), gain=np.sqrt(0.5))
        return y + x


class MinibatchStd(nn.Module):
    def __init__(self, group_size=4):
        super().__init__()
        self.group_size = group_size

    def forward(self, x):
        n, c, h, w = x.shape
        g = min(self.group_size, n)
        y = x.reshape(g, -1, c, h, w)
        y = y - y.mean(0)
        y = (y.square().mean(0) + 1e-8).sqrt().mean(dim=[1, 2, 3])
        y = y.reshape(-1, 1, 1, 1).repeat(g, 1, h, w)
        return torch.cat([x, y], dim=1)


def make_trunk(img_res, img_channels, channel_base, channel_max, conv_clamp=256, num_fp16_res=0):
    log2 = int(np.log2(img_res))
    res = [2 ** i for i in range(log2, 2, -1)]
    ch = {r: min(channel_base // r, channel_max) for r in res + [4]}
    fp16_from = max(2 ** (log2 + 1 - num_fp16_res), 8) if num_fp16_res > 0 else 10 ** 9
    blocks = [DBlock(ch[r], ch[r // 2], img_channels, first=(r == img_res),
                     conv_clamp=conv_clamp, use_fp16=(r >= fp16_from)) for r in res]
    return nn.Sequential(*blocks), ch[4]


class Discriminator(nn.Module):
    def __init__(self, img_res=256, img_channels=1, channel_base=32768, channel_max=512,
                 mbstd_group=4, conv_clamp=256, num_fp16_res=0):
        super().__init__()
        self.trunk, c4 = make_trunk(img_res, img_channels, channel_base, channel_max, conv_clamp, num_fp16_res)
        self.mbstd = MinibatchStd(mbstd_group)
        self.conv = EqConv2d(c4 + 1, c4, 3, conv_clamp=conv_clamp)
        self.fc = EqLinear(c4 * 16, c4, act="lrelu")
        self.out = EqLinear(c4, 1)

    def forward(self, img):
        x = self.trunk(img).float() # phần cuối luôn tính ở fp32
        x = self.conv(self.mbstd(x))
        return self.out(self.fc(x.flatten(1)))
