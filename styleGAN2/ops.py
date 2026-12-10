import numpy as np
import torch
import torch.nn.functional as F

SQRT2 = float(np.sqrt(2.0))


def make_filter(taps=(1, 3, 3, 1)):
    f = torch.tensor(taps, dtype=torch.float32)
    f = f.outer(f)
    return f / f.sum()


BLUR = make_filter() # dùng chung cho mọi lớp


def bias_act(x, b=None, act="linear", gain=1.0, clamp=None, dim=1):
    if b is not None:
        shape = [1] * x.ndim
        shape[dim] = -1
        x = x + b.reshape(shape)
    if act == "lrelu":
        x = F.leaky_relu(x, 0.2) * SQRT2
    elif act != "linear":
        raise ValueError(act)
    if gain != 1:
        x = x * gain
    if clamp is not None:
        x = x.clamp(-clamp, clamp)
    return x


def upfirdn2d(x, f=None, up=1, down=1, padding=(0, 0, 0, 0), gain=1.0):
    n, c, h, w = x.shape
    if f is None:
        f = torch.ones(1, 1)
    if up > 1:
        x = x.reshape(n, c, h, 1, w, 1)
        x = F.pad(x, [0, up - 1, 0, 0, 0, up - 1])
        x = x.reshape(n, c, h * up, w * up)
    p0, p1, q0, q1 = padding
    x = F.pad(x, [max(p0, 0), max(p1, 0), max(q0, 0), max(q1, 0)])
    x = x[:, :, max(-q0, 0): x.shape[2] - max(-q1, 0), max(-p0, 0): x.shape[3] - max(-p1, 0)]
    k = (f * gain).to(device=x.device, dtype=x.dtype).flip([0, 1]) # nhân chập thật = tương quan với bộ lọc lật
    k = k[None, None].repeat(c, 1, 1, 1)
    x = F.conv2d(x, k, groups=c)
    return x[:, :, ::down, ::down]


def _padding4(padding):
    return (padding,) * 4 if isinstance(padding, int) else tuple(padding)


def conv2d_resample(x, w, f=BLUR, up=1, down=1, padding=0, groups=1, flip_weight=True, fused_up=True):
    assert not (up > 1 and down > 1)
    out_ch, in_per_g, kh, kw = w.shape
    fh, fw = f.shape if f is not None else (1, 1)
    px0, px1, py0, py1 = _padding4(padding)
    if up > 1:
        px0 += (fw + up - 1) // 2
        px1 += (fw - up) // 2
        py0 += (fh + up - 1) // 2
        py1 += (fh - up) // 2
    if down > 1:
        px0 += (fw - down + 1) // 2
        px1 += (fw - down) // 2
        py0 += (fh - down + 1) // 2
        py1 += (fh - down) // 2

    w_plain = w if (flip_weight or (kw == 1 and kh == 1)) else w.flip([2, 3])

    if up == 1 and down == 1:
        return F.conv2d(x, w_plain, padding=padding, groups=groups)

    if down > 1:
        x = upfirdn2d(x, f, padding=(px0, px1, py0, py1))
        return F.conv2d(x, w_plain, stride=down, groups=groups)

    if not fused_up:  # đường chậm
        x = upfirdn2d(x, f, up=up, padding=(px0, px1, py0, py1), gain=up ** 2)
        return F.conv2d(x, w_plain, groups=groups)

    # đường nhanh: conv chuyển vị rồi làm mượt
    if groups == 1:
        wt = w.transpose(0, 1)
    else:
        wt = w.reshape(groups, out_ch // groups, in_per_g, kh, kw).transpose(1, 2)
        wt = wt.reshape(groups * in_per_g, out_ch // groups, kh, kw)
    if flip_weight and (kw > 1 or kh > 1):
        wt = wt.flip([2, 3])
    px0 -= kw - 1
    px1 -= kw - up
    py0 -= kh - 1
    py1 -= kh - up
    pxt = max(min(-px0, -px1), 0)
    pyt = max(min(-py0, -py1), 0)
    x = F.conv_transpose2d(x, wt, stride=up, padding=(pyt, pxt), groups=groups)
    return upfirdn2d(x, f, padding=(px0 + pxt, px1 + pxt, py0 + pyt, py1 + pyt), gain=up ** 2)
