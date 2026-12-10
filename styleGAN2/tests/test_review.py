import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import torch
from styleGAN2 import Generator, Discriminator, Encoder
from styleGAN2.layers import modulated_conv

torch.manual_seed(1)
SMALL = dict(channel_base=1024, channel_max=32)

# 1) modulated_conv: fused == không fused (cả up=2, cả demodulate=False)
x = torch.randn(3, 6, 8, 8); w = torch.randn(5, 6, 3, 3); s = torch.rand(3, 6) + 0.5
noise = torch.randn(3, 1, 16, 16) * 0.1
for up, pad, demod, wt in [(1, 1, True, w), (2, 1, True, w), (1, 0, False, torch.randn(4, 6, 1, 1))]:
    nz = noise if up == 2 else None
    a = modulated_conv(x, wt, s, demodulate=demod, up=up, padding=pad, noise=nz, fused=True)
    b = modulated_conv(x, wt, s, demodulate=demod, up=up, padding=pad, noise=nz, fused=False)
    print(f"fused vs không-fused up={up} demod={demod}: {(a-b).abs().max():.2e}")
    assert torch.allclose(a, b, atol=1e-4)

# 2) toàn generator: hai cách cho cùng ảnh; mặc định 'inference_only' = không-fused khi train
g = Generator(img_res=64, img_channels=1, **SMALL)
z = torch.randn(4, 512)
g.eval()
with torch.no_grad():
    ws = g.broadcast(g.mapping(z))
    a = g.synthesis(ws, "const", fused_modconv=True)
    b = g.synthesis(ws, "const", fused_modconv=False)
print("toàn generator fused vs không-fused:", (a - b).abs().max().item()); assert torch.allclose(a, b, atol=1e-3)
g.train()
used = []
orig = modulated_conv
import styleGAN2.generator as gm
gm.modulated_conv = lambda *a, **k: (used.append(k.get("fused")), orig(*a, **k))[1]
g.synthesis(ws.detach(), "const")
gm.modulated_conv = orig
print("chế độ train dùng fused =", set(used)); assert used and set(used) == {False}
# gradient bậc hai qua đường không-fused (path length)
wsr = g.broadcast(g.mapping(z)).detach().requires_grad_(True)
img = g.synthesis(wsr)
gp, = torch.autograd.grad((img * torch.randn_like(img)).sum(), wsr, create_graph=True)
gp.square().sum().backward(); print("path length bậc hai qua đường không-fused: OK")

# 3) ảnh 3 kênh cho G, D, E
g3 = Generator(img_res=64, img_channels=3, **SMALL).eval()
d3 = Discriminator(img_res=64, img_channels=3, **SMALL)
e3 = Encoder(img_res=64, img_channels=3, num_ws=g3.num_ws, **SMALL)
im = g3(torch.randn(2, 512), noise_mode="const")
assert im.shape == (2, 3, 64, 64) and d3(im).shape == (2, 1) and e3(im)[0].shape == (2, g3.num_ws, 512)
print("G, D, E chạy với ảnh 3 kênh: OK")

# 4) conv_clamp có ở epilogue của D và encoder
assert d3.conv.conv_clamp == 256 and e3.conv.conv_clamp == 256
print("conv_clamp=256 ở lớp conv cuối của D và E: OK")

# 5) truncation_cutoff
g.eval()
with torch.no_grad():
    g.mapping.w_avg.copy_(torch.randn(512))
    ws = g.broadcast(g.mapping(z))
    t = g.truncate(ws, 0.0, cutoff=5)
    assert torch.allclose(t[:, :5], g.mapping.w_avg.expand(4, 5, 512)) and torch.allclose(t[:, 5:], ws[:, 5:])
    assert torch.allclose(g.truncate(ws, 0.0), g.mapping.w_avg.expand_as(ws))
    assert torch.allclose(g.truncate(ws, 1.0), ws)
print("truncation_psi / truncation_cutoff: OK")

# 6) đường co nhỏ trước khi chạy fp16 (không-fused) vẫn cho cùng kết quả demod
try:
    xh = x.half(); a = modulated_conv(xh, w, s, demodulate=True, up=1, padding=1, fused=False).float()
    ref = modulated_conv(x, w, s, demodulate=True, up=1, padding=1, fused=True)
    print("không-fused ở fp16 (CPU) so với fp32 fused:", (a - ref).abs().max().item()); assert (a - ref).abs().max() < 0.05
except RuntimeError as err:
    print("bỏ qua test fp16 trên CPU (không hỗ trợ):", str(err)[:60])
print("TẤT CẢ test_review ĐẠT")
