import numpy as np
import torch
from PIL import Image, ImageDraw

from .counterfactual import blackbox_prob, generate_counterfactual
from ..agent.agent import build_layer_mask

DEFAULT_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.99]


def progressive_counterfactuals(G, E, agent, blackbox, x_m11, target_idx, mode="bernoulli", levels=None, opt_cfg=None):
    levels = levels or DEFAULT_LEVELS
    opt_cfg = dict(opt_cfg or {})
    device = x_m11.device
    space = opt_cfg.get("space", "stylespace")
    ws_start = opt_cfg.get("ws_start", 6)
    min_res = opt_cfg.get("min_res", 32)
    noise_mode = opt_cfg.get("noise_mode", "const")
    direct_bb = opt_cfg.get("direct_blackbox", False)
    residual = opt_cfg.get("residual", False)

    with torch.no_grad():
        g_ch = getattr(G.synthesis, "img_channels", x_m11.shape[1])
        if x_m11.shape[1] == 1 and g_ch == 3:
            x_in = x_m11.repeat(1, 3, 1, 1)
        elif x_m11.shape[1] == 3 and g_ch == 1:
            x_in = x_m11.mean(dim=1, keepdim=True)
        else:
            x_in = x_m11
        ws, _ = E(x_in)
        if space == "wplus":
            s0 = ws.detach()
            base_styles = None
            mask = torch.zeros_like(s0)
            mask[:, ws_start:] = 1.0
            rec0 = G.synthesis.render(G.synthesis.compute_styles(s0), noise_mode=noise_mode) if residual else None
        else:
            base_styles = [st.detach() for st in G.synthesis.compute_styles(ws)]
            s0 = G.synthesis.styles_to_vector(base_styles).detach()
            mask = build_layer_mask(G.synthesis, min_res=min_res, device=device)
            if not direct_bb and hasattr(agent, "active_mask"):
                mask = mask * agent.active_mask
            rec0 = G.synthesis.render(base_styles, noise_mode=noise_mode) if residual else None

        if direct_bb or agent is None:
            p0 = blackbox_prob(blackbox, x_m11, target_idx).mean().item()
        else:
            lg0 = agent(s0)
            p0 = (torch.softmax(lg0, dim=1) if mode == "softmax" else torch.sigmoid(lg0))[:, target_idx].mean().item()

    c_min, c_max = min(levels), max(levels)
    _, delta_neg = generate_counterfactual(
        G, E, agent, x_m11, target_idx=target_idx, target_prob=c_min, mode=mode, blackbox=blackbox,
        return_delta=True, **opt_cfg
    )
    _, delta_pos = generate_counterfactual(
        G, E, agent, x_m11, target_idx=target_idx, target_prob=c_max, mode=mode, blackbox=blackbox,
        return_delta=True, **opt_cfg
    )

    outs = []
    with torch.no_grad():
        for c in levels:
            if c <= p0:
                alpha = (p0 - c) / max(p0 - c_min, 1e-6)
                delta_c = alpha * delta_neg
            else:
                alpha = (c - p0) / max(c_max - p0, 1e-6)
                delta_c = alpha * delta_pos
            s_c = s0 + delta_c * mask
            styles = G.synthesis.compute_styles(s_c) if space == "wplus" else G.synthesis.vector_to_styles(s_c, base_styles)
            img = G.synthesis.render(styles, noise_mode=noise_mode)
            if residual:
                img = (x_in + img - rec0).clamp(-1.0, 1.0)
            outs.append((img.clamp(-1.0, 1.0) + 1.0) * 0.5)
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
