import copy
import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from . import distributed as dst
from .data import InfiniteSampler, XrayDataset, list_images
from .discriminator import Discriminator
from .encoder import Encoder
from .generator import Generator
from .losses import ClassifierKL, Perceptual, d_fake, d_real, g_adv, path_length_penalty, r1_penalty


def save_grid(imgs, path, nrow):
    x = ((imgs.detach().float().cpu().clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
    n, c, h, w = x.shape
    ncol = int(np.ceil(n / nrow))
    canvas = np.zeros((c, ncol * h, nrow * w), dtype=np.uint8)
    for i in range(n):
        r, col = divmod(i, nrow)
        canvas[:, r * h:(r + 1) * h, col * w:(col + 1) * w] = x[i]
    canvas = canvas[0] if c == 1 else canvas.transpose(1, 2, 0)
    Image.fromarray(canvas).save(path)


def set_trainable(modules_on, modules_off):
    for m in modules_on:
        m.requires_grad_(True)
    for m in modules_off:
        m.requires_grad_(False)


class Trainer:
    def __init__(self, a, device, rank, world):
        self.a, self.dev, self.rank, self.world = a, device, rank, world
        self.main = rank == 0
        if self.main:
            os.makedirs(a.outdir, exist_ok=True)
        dst.barrier()

        # kích thước batch 
        assert a.batch % world == 0, "--batch phải chia hết cho số GPU"
        self.per_gpu = a.batch // world
        self.bg = a.batch_gpu or self.per_gpu
        assert self.per_gpu % self.bg == 0, "batch mỗi GPU phải chia hết cho --batch-gpu"
        assert self.bg >= 4, "--batch-gpu phải >= 4 (minibatch std của discriminator dùng nhóm 4)"
        self.n_acc = self.per_gpu // self.bg

        # mạng
        torch.manual_seed(a.seed)
        common = dict(channel_base=a.channel_base, channel_max=a.channel_max, num_fp16_res=a.num_fp16_res)
        self.G = Generator(img_res=a.img_res, img_channels=a.img_channels, mapping_layers=a.map_layers,
                           fused_modconv=a.fused_modconv, **common).to(device)
        self.D = Discriminator(img_res=a.img_res, img_channels=a.img_channels, **common).to(device)
        self.E = Encoder(img_res=a.img_res, img_channels=a.img_channels, num_ws=self.G.num_ws, **common).to(device)
        self.G_ema = copy.deepcopy(self.G).eval().requires_grad_(False)
        self.E_ema = copy.deepcopy(self.E).eval().requires_grad_(False)
        self.G.train().requires_grad_(False); self.D.train().requires_grad_(False); self.E.train().requires_grad_(False)
        self.percep = Perceptual(a.lpips_net).to(device) if a.lw_lpips > 0 else None
        if a.lw_cls > 0 and not a.cls_ckpt:
            raise ValueError("Cần truyền --cls-ckpt khi --lw-cls > 0.")
        self.cls_loss = ClassifierKL(a.cls_ckpt, mode=a.cls_mode).to(device) if a.lw_cls > 0 else None

        # optimizer (lr và betas chỉnh theo lazy regularization)
        def make_opt(module, lr, interval):
            r = interval / (interval + 1) if interval else 1.0
            return torch.optim.Adam(module.parameters(), lr=lr * r, betas=(0.0 ** r, 0.99 ** r), eps=1e-8)
        self.opt_G = make_opt(self.G, a.glr, a.pl_interval if a.pl_weight > 0 else 0)
        self.opt_D = make_opt(self.D, a.dlr, a.r1_interval)
        self.opt_E = make_opt(self.E, a.elr, 0)
        self.pl_mean = torch.zeros([], device=device)

        # trạng thái huấn luyện, nối tiếp từ checkpoint nếu có 
        self.cur_nimg, self.it, self.tick = 0, 0, 0
        self.resume()
        dst.broadcast_params([self.G, self.D, self.E, self.G_ema, self.E_ema])
        dst.assert_in_sync([self.G, self.D, self.E], "ngay sau khi broadcast")
        self.E.w_avg.copy_(self.G.mapping.w_avg)

        # dữ liệu
        files = list_images(a.data, a.csv_path_col, a.csv_filter, a.csv_root, a.limit)
        self.ds = XrayDataset(files, a.img_res, a.img_channels)
        sampler = InfiniteSampler(len(self.ds), rank, world, a.seed)
        self.loader = torch.utils.data.DataLoader(
            self.ds, sampler=sampler, batch_size=self.bg, num_workers=a.workers,
            pin_memory=device.type == "cuda", prefetch_factor=2 if a.workers > 0 else None)
        if self.main:
            idx = np.random.RandomState(123).choice(len(self.ds), min(8, len(self.ds)), replace=False)
            self.grid_real = torch.stack([self.ds[int(i)] for i in idx]).to(device)
            self.grid_z = torch.randn(16, self.G.z_dim, device=device, generator=torch.Generator(device).manual_seed(7))
        self.acc, self.cnt = {}, {}
        self.log(f"ảnh huấn luyện: {len(self.ds)} | GPU: {world} | batch {a.batch} = {world} GPU x {self.n_acc} x {self.bg}")
        self.log(f"tham số: G {self.n_params(self.G):.1f}M  D {self.n_params(self.D):.1f}M  E {self.n_params(self.E):.1f}M")

    # tiện ích
    @staticmethod
    def n_params(m):
        return sum(p.numel() for p in m.parameters()) / 1e6

    def log(self, msg):
        if not self.main:
            return
        print(msg, flush=True)
        with open(os.path.join(self.a.outdir, "log.txt"), "a") as f:
            f.write(msg + "\n")

    def stat(self, name, v):
        v = v.detach().float().mean()
        self.acc[name] = self.acc.get(name, 0) + v
        self.cnt[name] = self.cnt.get(name, 0) + 1

    # lưu / nối tiếp
    def state(self, full=True):
        s = dict(G=self.G.state_dict(), D=self.D.state_dict(), E=self.E.state_dict(),
                 G_ema=self.G_ema.state_dict(), E_ema=self.E_ema.state_dict(),
                 cur_nimg=self.cur_nimg, it=self.it, tick=self.tick, args=vars(self.a))
        if full:
            s.update(opt_G=self.opt_G.state_dict(), opt_D=self.opt_D.state_dict(),
                     opt_E=self.opt_E.state_dict(), pl_mean=self.pl_mean)
        return s

    def save(self, name, full=True):
        path = os.path.join(self.a.outdir, name)
        torch.save(self.state(full), path + ".tmp")
        os.replace(path + ".tmp", path)

    def resume(self):
        r = self.a.resume
        if not r:
            return
        path = os.path.join(self.a.outdir, "snapshot-latest.pt") if r == "latest" else r
        if not os.path.exists(path):
            if r == "latest":
                self.log("Chưa có snapshot-latest.pt, bắt đầu từ đầu.")
                return
            raise FileNotFoundError(path)
        s = torch.load(path, map_location=self.dev, weights_only=False)
        for k in ("G", "D", "E", "G_ema", "E_ema"):
            getattr(self, k).load_state_dict(s[k])
        if "opt_G" in s:
            self.opt_G.load_state_dict(s["opt_G"]); self.opt_D.load_state_dict(s["opt_D"])
            self.opt_E.load_state_dict(s["opt_E"]); self.pl_mean = s["pl_mean"].to(self.dev)
        self.cur_nimg, self.it, self.tick = s["cur_nimg"], s["it"], s["tick"]
        self.log(f"Nối tiếp từ {path}: {self.cur_nimg / 1000:.1f} kimg, vòng {self.it}")

    # các pha huấn luyện
    def phase_G_main(self, reals, zs):
        a = self.a
        set_trainable([self.G, self.E], [self.D])
        self.opt_G.zero_grad(set_to_none=True); self.opt_E.zero_grad(set_to_none=True)
        for x, z in zip(reals, zs):
            w_z = self.G.mapping(z, update_avg=True)
            fake = self.G.synthesis(self.G.broadcast(w_z)) # luồng nhiễu
            ws_e, delta = self.E(x) # luồng mã hóa
            rec = self.G.synthesis(ws_e)
            adv_n, adv_r = g_adv(self.D(fake)).mean(), g_adv(self.D(rec)).mean()
            l1 = (rec - x).abs().mean()
            lp = self.percep(rec, x).mean() if self.percep is not None else torch.zeros([], device=x.device)
            w_rec = (self.E(rec)[0] - ws_e.detach()).abs().mean() if a.lw_w > 0 else torch.zeros([], device=x.device)
            if a.lw_w_noise > 0:
                ws_fake, delta_fake = self.E(fake.detach())
                w_base_fake = (ws_fake - delta_fake)[:, 0, :]
                w_noise = (w_base_fake - w_z.detach()).abs().mean()
            else:
                w_noise = torch.zeros([], device=x.device)
            cls_l = self.cls_loss(x, rec).mean() if self.cls_loss is not None else torch.zeros([], device=x.device)
            dpen = self.E.delta_penalty(delta)
            loss = (adv_n + a.lw_adv_rec * adv_r + a.lw_l1 * l1 + a.lw_lpips * lp
                    + a.lw_w * w_rec + a.lw_w_noise * w_noise + a.lw_cls * cls_l + a.lw_delta * dpen)
            (loss / self.n_acc).backward()
            for n, v in [("G/adv_noise", adv_n), ("G/adv_rec", adv_r), ("rec/l1", l1),
                         ("rec/lpips", lp), ("rec/w", w_rec), ("rec/w_noise", w_noise),
                         ("rec/cls", cls_l), ("rec/delta", dpen)]:
                self.stat(n, v)
        dst.sync_grads(list(self.G.parameters()) + list(self.E.parameters()))
        torch.nn.utils.clip_grad_norm_(self.G.parameters(), 10.0)
        torch.nn.utils.clip_grad_norm_(self.E.parameters(), 10.0)
        self.opt_G.step()
        self.opt_E.step()

    def phase_G_reg(self, zs):
        a = self.a
        set_trainable([self.G], [self.D, self.E])
        self.opt_G.zero_grad(set_to_none=True)
        for z in zs:
            pen, self.pl_mean = path_length_penalty(self.G, z, self.pl_mean, a.pl_decay, a.pl_batch_shrink)
            loss = pen.mean() * a.pl_weight * a.pl_interval
            (loss / self.n_acc).backward()
            self.stat("reg/pl", pen)
        dst.sync_grads(self.G.parameters())
        self.opt_G.step()

    def phase_D_main(self, reals, zs):
        a = self.a
        set_trainable([self.D], [self.G, self.E])
        self.opt_D.zero_grad(set_to_none=True)
        for x, z in zip(reals, zs):
            with torch.no_grad():
                fake = self.G(z)
                rec = self.G.synthesis(self.E(x)[0])
            lr_, ln_, lc_ = self.D(x), self.D(fake), self.D(rec)
            loss = d_real(lr_).mean() + 0.5 * (d_fake(ln_).mean() + d_fake(lc_).mean())
            (loss / self.n_acc).backward()
            for n, v in [("D/loss_real", d_real(lr_)), ("D/loss_fake_noise", d_fake(ln_)),
                         ("D/loss_fake_rec", d_fake(lc_)), ("D/logit_real", lr_), ("D/logit_fake", ln_)]:
                self.stat(n, v)
        dst.sync_grads(self.D.parameters())
        self.opt_D.step()

    def phase_D_reg(self, reals):
        a = self.a
        set_trainable([self.D], [self.G, self.E])
        self.opt_D.zero_grad(set_to_none=True)
        for x in reals:
            pen = r1_penalty(self.D, x)
            loss = pen.mean() * (a.r1_gamma / 2) * a.r1_interval
            (loss / self.n_acc).backward()
            self.stat("reg/r1", pen)
        dst.sync_grads(self.D.parameters())
        self.opt_D.step()

    @torch.no_grad()
    def update_ema(self):
        a = self.a
        nimg = a.ema_kimg * 1000
        if a.ema_rampup:
            nimg = min(nimg, self.cur_nimg * a.ema_rampup)
        beta = 0.5 ** (a.batch / max(nimg, 1e-8))
        for live, ema in [(self.G, self.G_ema), (self.E, self.E_ema)]:
            for p, pe in zip(live.parameters(), ema.parameters()):
                pe.copy_(p.lerp(pe, beta))
            for b, be in zip(live.buffers(), ema.buffers()):
                be.copy_(b)

    def train_step(self, it_loader):
        a = self.a
        reals = [next(it_loader).to(self.dev, non_blocking=True) for _ in range(self.n_acc)]
        zs = [torch.randn(self.bg, self.G.z_dim, device=self.dev) for _ in range(self.n_acc)]
        self.phase_G_main(reals, zs)
        if a.pl_weight > 0 and a.pl_interval and self.it % a.pl_interval == 0:
            self.phase_G_reg(zs)
        self.phase_D_main(reals, zs)
        if a.r1_gamma > 0 and a.r1_interval and self.it % a.r1_interval == 0:
            self.phase_D_reg(reals)
        set_trainable([], [self.G, self.D, self.E])
        with torch.no_grad(): # w trung bình: đồng bộ giữa GPU, encoder bám theo
            dst.all_reduce_mean_(self.G.mapping.w_avg)
            self.E.w_avg.copy_(self.G.mapping.w_avg)
        self.update_ema()
        self.cur_nimg += a.batch
        self.it += 1

    # kết thúc mỗi tick
    @torch.no_grad()
    def write_grids(self):
        kimg = int(self.cur_nimg / 1000)
        z = self.grid_z
        fakes = self.G_ema.synthesis(self.G_ema.broadcast(self.G_ema.mapping(z)), noise_mode="const")
        save_grid(fakes, os.path.join(self.a.outdir, f"fakes{kimg:06d}.png"), 4)
        rec = self.G.synthesis(self.E(self.grid_real)[0], noise_mode="const")
        n = len(self.grid_real)
        save_grid(torch.cat([self.grid_real, rec]), os.path.join(self.a.outdir, f"recon{kimg:06d}.png"), n)
        return (rec - self.grid_real).abs().mean().item()

    def end_tick(self, secs, nimg_tick):
        a = self.a
        self.tick += 1
        dst.assert_in_sync([self.G, self.D, self.E], f"ở tick {self.tick}")
        stats = {k: (self.acc[k] / self.cnt[k]).item() for k in self.acc}
        self.acc, self.cnt = {}, {}
        kimg = self.cur_nimg / 1000
        line = f"tick {self.tick:<4d} kimg {kimg:<8.1f} {secs / max(nimg_tick / 1000, 1e-9):6.1f} s/kimg"
        if self.dev.type == "cuda":
            line += f" | bộ nhớ {torch.cuda.max_memory_allocated(self.dev) / 2 ** 30:.1f} GB"
        self.log(line + " | " + " ".join(f"{k}={v:.3f}" for k, v in stats.items()))
        if self.main:
            with open(os.path.join(a.outdir, "stats.jsonl"), "a") as f:
                f.write(json.dumps(dict(tick=self.tick, kimg=kimg, sec_per_kimg=secs / max(nimg_tick / 1000, 1e-9), **stats)) + "\n")
            if self.tick % a.grid_ticks == 0:
                self.log(f"   L1 tái tạo trên lô cố định: {self.write_grids():.4f}")
            self.save("snapshot-latest.pt", full=True)
            if self.tick % a.snap_ticks == 0:
                self.save(f"weights-{int(kimg):06d}.pt", full=False)
                olds = sorted(f for f in os.listdir(a.outdir) if f.startswith("weights-") and f.endswith(".pt"))
                for f in olds[:-a.keep_snaps] if a.keep_snaps > 0 else []:
                    os.remove(os.path.join(a.outdir, f))

    # vòng lặp chính
    def run(self):
        a = self.a
        if self.main:
            with open(os.path.join(a.outdir, "args.json"), "w") as f:
                json.dump(vars(a), f, indent=1)
        it_loader = iter(self.loader)
        t_start = time.time()
        tick_t, tick_nimg = time.time(), self.cur_nimg
        total = a.kimg * 1000
        while True:
            self.train_step(it_loader)
            done = self.cur_nimg >= total
            if not done and self.cur_nimg < tick_nimg + a.tick_kimg * 1000:
                continue
            self.end_tick(time.time() - tick_t, self.cur_nimg - tick_nimg)
            stop = torch.tensor([float(a.max_hours > 0 and (time.time() - t_start) > a.max_hours * 3600)], device=self.dev)
            if dst.is_dist():
                dist.broadcast(stop, 0)
            if done or stop.item() > 0:
                if stop.item() > 0 and not done:
                    self.log(f"Đạt giới hạn --max-hours={a.max_hours}. Đã lưu snapshot-latest.pt, chạy lại với --resume latest để tiếp tục.")
                if self.main:
                    self.write_grids()
                    self.save("snapshot-latest.pt", full=True)
                    self.save(f"weights-{int(self.cur_nimg / 1000):06d}.pt", full=False)
                break
            tick_t, tick_nimg = time.time(), self.cur_nimg
        self.log("Xong.")
