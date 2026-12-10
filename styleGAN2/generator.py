import numpy as np
import torch
import torch.nn as nn

from .layers import EqLinear, modulated_conv
from .ops import SQRT2, bias_act, upfirdn2d, BLUR


def normalize_2nd_moment(x, eps=1e-8):
    return x * (x.square().mean(dim=1, keepdim=True) + eps).rsqrt()


class MappingNetwork(nn.Module):
    def __init__(self, z_dim=512, w_dim=512, num_layers=8, lr_mul=0.01, w_avg_beta=0.998):
        super().__init__()
        self.z_dim, self.w_dim, self.w_avg_beta = z_dim, w_dim, w_avg_beta
        dims = [z_dim] + [w_dim] * num_layers
        self.layers = nn.ModuleList(
            [EqLinear(dims[i], dims[i + 1], act="lrelu", lr_mul=lr_mul) for i in range(num_layers)])
        self.register_buffer("w_avg", torch.zeros(w_dim))

    def forward(self, z, update_avg=False):
        x = normalize_2nd_moment(z.float())
        for layer in self.layers:
            x = layer(x)
        if update_avg:
            self.w_avg.copy_(x.detach().mean(0).lerp(self.w_avg, self.w_avg_beta))
        return x


class StyledConv(nn.Module):
    def __init__(self, in_ch, out_ch, w_dim, res, up=1, conv_clamp=256):
        super().__init__()
        self.in_ch, self.out_ch, self.res, self.up, self.conv_clamp = in_ch, out_ch, res, up, conv_clamp
        self.affine = EqLinear(w_dim, in_ch, bias_init=1.0)
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, 3, 3))
        self.noise_strength = nn.Parameter(torch.zeros([]))
        self.register_buffer("noise_const", torch.randn(res, res))
        self.bias = nn.Parameter(torch.zeros(out_ch))

    def forward(self, x, style, noise_mode="random", fused=True):
        noise = None
        if noise_mode == "random":
            noise = torch.randn(x.shape[0], 1, self.res, self.res, device=x.device) * self.noise_strength
        elif noise_mode == "const":
            noise = self.noise_const * self.noise_strength
        x = modulated_conv(x, self.weight, style, demodulate=True, up=self.up, padding=1, noise=noise, fused=fused)
        return bias_act(x, self.bias.to(x.dtype), act="lrelu", clamp=self.conv_clamp)


class ToRGB(nn.Module):
    def __init__(self, in_ch, img_ch, w_dim, conv_clamp=256):
        super().__init__()
        self.affine = EqLinear(w_dim, in_ch, bias_init=1.0)
        self.weight = nn.Parameter(torch.randn(img_ch, in_ch, 1, 1))
        self.bias = nn.Parameter(torch.zeros(img_ch))
        self.weight_gain = 1 / np.sqrt(in_ch)
        self.conv_clamp = conv_clamp

    def forward(self, x, style, fused=True):
        x = modulated_conv(x, self.weight, style.float() * self.weight_gain, demodulate=False, fused=fused)
        return bias_act(x, self.bias.to(x.dtype), clamp=self.conv_clamp)


class SynthBlock(nn.Module):
    def __init__(self, in_ch, out_ch, w_dim, res, img_ch, use_fp16=False):
        super().__init__()
        self.res, self.use_fp16 = res, use_fp16
        self.is_first = (in_ch == 0)
        if self.is_first:
            self.const = nn.Parameter(torch.randn(out_ch, res, res))
        else:
            self.conv0 = StyledConv(in_ch, out_ch, w_dim, res, up=2)
        self.conv1 = StyledConv(out_ch, out_ch, w_dim, res)
        self.torgb = ToRGB(out_ch, img_ch, w_dim)

    def style_layers(self):
        return ([] if self.is_first else [self.conv0]) + [self.conv1, self.torgb]

    def forward(self, x, img, styles, noise_mode, fused=True):
        dtype = torch.float16 if (self.use_fp16 and styles[0].is_cuda) else torch.float32
        it = iter(styles)
        if self.is_first:
            x = self.const.to(dtype).unsqueeze(0).repeat(styles[0].shape[0], 1, 1, 1)
        else:
            x = self.conv0(x.to(dtype), next(it), noise_mode, fused)
        x = self.conv1(x, next(it), noise_mode, fused)
        if img is not None:
            img = upfirdn2d(img, BLUR, up=2, padding=(2, 1, 2, 1), gain=4)
        y = self.torgb(x, next(it), fused).float()
        return x, (y if img is None else img + y)


class SynthesisNetwork(nn.Module):
    def __init__(self, w_dim=512, img_res=256, img_channels=1, channel_base=32768, channel_max=512,
                 num_fp16_res=0, fused_modconv="inference_only"):
        super().__init__()
        self.fused_modconv = fused_modconv   # True | False | "inference_only" (chỉ fused khi eval, như repo lúc train)
        self.w_dim, self.img_res, self.img_channels = w_dim, img_res, img_channels
        log2 = int(np.log2(img_res))
        self.block_res = [2 ** i for i in range(2, log2 + 1)]
        ch = {r: min(channel_base // r, channel_max) for r in self.block_res}
        fp16_from = max(2 ** (log2 + 1 - num_fp16_res), 8) if num_fp16_res > 0 else 10 ** 9
        self.blocks = nn.ModuleList([
            SynthBlock(ch[r // 2] if r > 4 else 0, ch[r], w_dim, r, img_channels, use_fp16=(r >= fp16_from))
            for r in self.block_res])

        # Danh sách phẳng các lớp có affine và chỉ số w mà mỗi lớp dùng.
        # Lớp conv thứ i dùng w[i]; ToRGB của một khối dùng cùng w với conv đầu của khối kế tiếp.
        self.style_layers, self.ws_index, n_conv = [], [], 0
        for blk in self.blocks:
            for layer in blk.style_layers():
                if isinstance(layer, ToRGB):
                    self.ws_index.append(n_conv)
                else:
                    self.ws_index.append(n_conv)
                    n_conv += 1
                self.style_layers.append(layer)
        self.num_ws = n_conv + 1
        self.is_rgb = [isinstance(layer, ToRGB) for layer in self.style_layers]
        self.style_dims = [layer.affine.weight.shape[0] for layer in self.style_layers]

    def compute_styles(self, ws):
        assert ws.shape[1:] == (self.num_ws, self.w_dim), ws.shape
        return [layer.affine(ws[:, i].float()) for layer, i in zip(self.style_layers, self.ws_index)]

    def render(self, styles, noise_mode="random", fused_modconv=None):
        fused = self.fused_modconv if fused_modconv is None else fused_modconv
        if fused == "inference_only":
            fused = not self.training
        x = img = None
        k = 0
        for blk in self.blocks:
            n = len(blk.style_layers())
            x, img = blk(x, img, styles[k:k + n], noise_mode, fused)
            k += n
        return img

    def forward(self, ws, noise_mode="random", fused_modconv=None):
        return self.render(self.compute_styles(ws), noise_mode, fused_modconv)

    # StyleSpace: gộp/tách các style (không gồm ToRGB) thành một vector phẳng
    def styles_to_vector(self, styles):
        return torch.cat([s for s, rgb in zip(styles, self.is_rgb) if not rgb], dim=1)

    def vector_to_styles(self, vec, base_styles):
        out, k = [], 0
        for s, rgb, d in zip(base_styles, self.is_rgb, self.style_dims):
            if rgb:
                out.append(s)
            else:
                out.append(vec[:, k:k + d]); k += d
        return out

    @property
    def style_space_dim(self):
        return sum(d for d, rgb in zip(self.style_dims, self.is_rgb) if not rgb)


class Generator(nn.Module):
    def __init__(self, z_dim=512, w_dim=512, img_res=256, img_channels=1, mapping_layers=8, **synthesis_kwargs):
        super().__init__()
        self.z_dim, self.w_dim = z_dim, w_dim
        self.synthesis = SynthesisNetwork(w_dim, img_res, img_channels, **synthesis_kwargs)
        self.mapping = MappingNetwork(z_dim, w_dim, mapping_layers)
        self.num_ws = self.synthesis.num_ws

    def broadcast(self, w):
        return w.unsqueeze(1).repeat(1, self.num_ws, 1)

    def truncate(self, ws, psi=1.0, cutoff=None):
        if psi == 1:
            return ws
        avg = self.mapping.w_avg
        if cutoff is None:
            return avg.lerp(ws, psi)
        return torch.cat([avg.lerp(ws[:, :cutoff], psi), ws[:, cutoff:]], dim=1)

    def forward(self, z, truncation_psi=1.0, truncation_cutoff=None, update_avg=False,
                noise_mode="random", fused_modconv=None):
        ws = self.broadcast(self.mapping(z, update_avg))
        ws = self.truncate(ws, truncation_psi, truncation_cutoff)
        return self.synthesis(ws, noise_mode, fused_modconv)
