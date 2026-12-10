import numpy as np
import torch
import torch.nn as nn

from .ops import BLUR, SQRT2, bias_act, conv2d_resample


class EqLinear(nn.Module):
    def __init__(self, in_features, out_features, act="linear", bias_init=0.0, lr_mul=1.0):
        super().__init__()
        self.act = act
        self.weight = nn.Parameter(torch.randn(out_features, in_features) / lr_mul)
        self.bias = nn.Parameter(torch.full([out_features], float(bias_init)))
        self.weight_gain = lr_mul / np.sqrt(in_features)
        self.bias_gain = lr_mul

    def forward(self, x):
        w = self.weight.to(x.dtype) * self.weight_gain
        b = self.bias.to(x.dtype) * self.bias_gain
        return bias_act(x.matmul(w.t()), b, act=self.act)


class EqConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, k, act="lrelu", bias=True, down=1, conv_clamp=None):
        super().__init__()
        self.act, self.down, self.conv_clamp = act, down, conv_clamp
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, k, k))
        self.bias = nn.Parameter(torch.zeros(out_ch)) if bias else None
        self.weight_gain = 1 / np.sqrt(in_ch * k * k)
        self.pad = k // 2

    def forward(self, x, gain=1.0):
        w = (self.weight * self.weight_gain).to(x.dtype)
        x = conv2d_resample(x, w, f=BLUR, down=self.down, padding=self.pad)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        clamp = self.conv_clamp * gain if self.conv_clamp is not None else None
        return bias_act(x, b, act=self.act, gain=gain, clamp=clamp)


def modulated_conv(x, weight, styles, demodulate=True, up=1, padding=0, noise=None, fused=True):
    n = x.shape[0]
    o, i, kh, kw = weight.shape
    flip = (up == 1)

    if not fused:
        weight_f, styles_f = weight.float(), styles.float()
        if x.dtype == torch.float16 and demodulate:
            # Demod không đổi khi nhân trọng số và style với hằng số, nên co nhỏ chúng để x*style không tràn fp16.
            weight_f = weight_f / (np.sqrt(i * kh * kw) * weight_f.abs().amax(dim=[1, 2, 3], keepdim=True))
            styles_f = styles_f / styles_f.abs().amax(dim=1, keepdim=True)
        if demodulate:
            w = weight_f.unsqueeze(0) * styles_f.reshape(n, 1, i, 1, 1)
            dcoefs = (w.square().sum(dim=[2, 3, 4]) + 1e-8).rsqrt() # [N,O]
        x = x * styles_f.to(x.dtype).reshape(n, i, 1, 1)
        x = conv2d_resample(x, weight_f.to(x.dtype), up=up, padding=padding, flip_weight=flip)
        if demodulate:
            x = x * dcoefs.to(x.dtype).reshape(n, o, 1, 1)
        return x if noise is None else x + noise.to(x.dtype)

    w = weight.unsqueeze(0).float() * styles.float().reshape(n, 1, i, 1, 1) # [N,O,I,k,k]
    if demodulate:
        w = w * (w.square().sum(dim=[2, 3, 4], keepdim=True) + 1e-8).rsqrt()
    x = x.reshape(1, n * i, *x.shape[2:])
    w = w.reshape(n * o, i, kh, kw).to(x.dtype)
    x = conv2d_resample(x, w, up=up, padding=padding, groups=n, flip_weight=flip)
    x = x.reshape(n, o, *x.shape[2:])
    return x if noise is None else x + noise.to(x.dtype)
