import numpy as np
import torch
from PIL import Image, ImageDraw

from common import DEVICE, N_BINS, bin_center


@torch.no_grad()
def progressive_counterfactuals(explainer, f, x01):
    B = x01.size(0)
    z = explainer.E(x01 * 2 - 1)
    outs = []
    for b in range(N_BINS):
        y = torch.full((B,), b, dtype=torch.long, device=x01.device)
        outs.append((explainer.G(z, y) + 1) / 2)
    xcs = torch.stack(outs, dim=1)
    preds = torch.stack([f(o) for o in outs], dim=1)
    return xcs, preds, f(x01)


def difference_map(xcs, blur_kernel=17, blur_sigma=5.0):
    import torchvision.transforms.functional as TF
    d = (xcs[:, 0] - xcs[:, -1]).abs().mean(dim=1, keepdim=True)
    if blur_kernel > 1 and blur_sigma > 0:
        d = TF.gaussian_blur(d, [blur_kernel, blur_kernel], [blur_sigma, blur_sigma])
    return d / d.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)


def _heat(d):
    import matplotlib
    cmap = matplotlib.colormaps["magma"]
    rgba = cmap(d.squeeze(0).cpu().numpy())
    return torch.from_numpy(rgba[..., :3]).permute(2, 0, 1).float()


def save_strip_png(path: str, x01, xcs, preds, fx):
    save_grid_png(path, x01, xcs, preds, fx, ncols=12)


def save_grid_png(path: str, x01, xcs, preds, fx, ncols=6, gap=8):
    gray = lambda t: t.detach().cpu().repeat(3, 1, 1)
    d = difference_map(xcs[None])[0]
    tiles = [gray(x01)] + [gray(t) for t in xcs] + [0.4 * gray(x01) + 0.6 * _heat(d)]
    c_vals = bin_center(torch.arange(N_BINS)).tolist()
    names = [f"Input f={fx:.2f}"] + [f"c={c:.2f} f={p:.2f}" for c, p in zip(c_vals, preds.tolist())]
    names.append("|x(c=0)-x(c=1)|")

    H, W = x01.shape[-2:]
    text_h = 24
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
        draw.text((x_pos + 6, y_pos + H + 4), title, fill=(255, 255, 255))

    canvas.save(path, dpi=(300, 300))
