import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .counterfactual import blackbox_prob, generate_counterfactual

DEFAULT_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.99]


def progressive_counterfactuals(G, E, agent, blackbox, x_m11, target_idx, mode="bernoulli", levels=None, opt_cfg=None):
    levels = levels or DEFAULT_LEVELS
    opt_cfg = opt_cfg or {}
    outs = []
    for c in levels:
        xc_m11 = generate_counterfactual(
            G, E, agent, x_m11, target_idx=target_idx, target_prob=c, mode=mode, blackbox=blackbox, **opt_cfg
        )
        outs.append((xc_m11 + 1.0) * 0.5)
    xcs01 = torch.stack(outs, dim=1)
    with torch.no_grad():
        preds = torch.stack([blackbox_prob(blackbox, o * 2.0 - 1.0, target_idx) for o in outs], dim=1)
        fx = blackbox_prob(blackbox, x_m11, target_idx)
    return xcs01, preds, fx


def difference_map(xcs01):
    d = (xcs01[:, 0] - xcs01[:, -1]).abs().mean(dim=1, keepdim=True)
    return d / d.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)


def _heat(d):
    import matplotlib
    cmap = matplotlib.colormaps["magma"]
    rgba = cmap(d.squeeze(0).cpu().numpy())
    return torch.from_numpy(rgba[..., :3]).permute(2, 0, 1).float()


def _to_rgb(t):
    t = t.detach().cpu()
    return t.repeat(3, 1, 1) if t.shape[0] == 1 else t


def save_strip_png(path: str, x01, xcs01, preds, fx, levels=None):
    save_grid_png(path, x01, xcs01, preds, fx, levels=levels, ncols=12)


def save_grid_png(path: str, x01, xcs01, preds, fx, levels=None, ncols=6, gap=8):
    levels = levels or DEFAULT_LEVELS
    d = difference_map(xcs01[None])[0]
    tiles = [_to_rgb(x01)] + [_to_rgb(t) for t in xcs01] + [0.4 * _to_rgb(x01) + 0.6 * _heat(d)]
    names = [f"Input f={fx:.2f}"] + [f"c={c:.2f} f={p:.2f}" for c, p in zip(levels, preds.tolist())]
    names.append("|x(c=0)-x(c=1)|")

    H, W = x01.shape[-2:]
    font_size = max(18, H // 12)
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()
    text_h = font_size + 12
    nrows = (len(tiles) + ncols - 1) // ncols

    canvas_w = ncols * W + (ncols + 1) * gap
    canvas_h = nrows * (H + text_h) + (nrows + 1) * gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 15, 15))
    draw = ImageDraw.Draw(canvas)

    for idx, (tile, title) in enumerate(zip(tiles, names)):
        r = idx // ncols
        c = idx % ncols
        tile_np = (tile.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        tile_img = Image.fromarray(tile_np)

        x_pos = gap + c * (W + gap)
        y_pos = gap + r * (H + text_h + gap)
        canvas.paste(tile_img, (x_pos, y_pos))
        draw.text((x_pos + 6, y_pos + H + 5), title, fill=(255, 255, 255), font=font)

    canvas.save(path, dpi=(300, 300))
