import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import numpy as np, torch
from styleGAN2 import Generator, Discriminator, Encoder, ops
from styleGAN2.layers import modulated_conv

torch.manual_seed(0)
SMALL = dict(channel_base=1024, channel_max=32)      # mạng nhỏ để test nhanh

# 1) cấu hình đầy đủ 256x256: số w, số style, số tham số
G = Generator(img_res=256, img_channels=1)
print("num_ws (256x256):", G.num_ws, "| số lớp có affine:", len(G.synthesis.style_layers))
print("chiều StyleSpace (không ToRGB):", G.synthesis.style_space_dim)
assert G.num_ws == 14 and len(G.synthesis.style_layers) == 20
n_params = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
print(f"tham số: G={n_params(G):.1f}M  D={n_params(Discriminator()):.1f}M  E={n_params(Encoder()):.1f}M")

# 2) lên mẫu ảnh trong ToRGB khớp repo
SG3 = os.environ.get("STYLEGAN3_DIR", "/home/claude/sg3")
if os.path.isdir(SG3):
    sys.path.insert(0, SG3)
    from torch_utils.ops import upfirdn2d as o_up
    im = torch.randn(2, 1, 8, 8)
    ref = o_up.upsample2d(im, o_up.setup_filter([1, 3, 3, 1]))
    mine = ops.upfirdn2d(im, ops.BLUR, up=2, padding=(2, 1, 2, 1), gain=4)
    print("upsample ảnh so với repo:", (ref - mine).abs().max().item()); assert torch.allclose(ref, mine, atol=1e-5)

# 3) conv điều chế == làm từng mẫu một bằng cách thường
x = torch.randn(3, 6, 8, 8); w = torch.randn(5, 6, 3, 3); s = torch.rand(3, 6) + 0.5
y = modulated_conv(x, w, s, demodulate=True, padding=1)
for i in range(3):
    wi = w * s[i].reshape(1, -1, 1, 1)
    wi = wi * (wi.square().sum([1, 2, 3], keepdim=True) + 1e-8).rsqrt()
    yi = torch.nn.functional.conv2d(x[i:i + 1], wi, padding=1)
    assert torch.allclose(y[i:i + 1], yi, atol=1e-5)
print("modulated_conv khớp tính từng mẫu")

# 4) generator nhỏ: hình dạng, tách style/render, label không tồn tại (không điều kiện)
g = Generator(img_res=64, img_channels=1, **SMALL).eval()
z = torch.randn(4, 512)
with torch.no_grad():
    w = g.mapping(z); ws = g.broadcast(w)
    a = g.synthesis(ws, noise_mode="const")
    styles = g.synthesis.compute_styles(ws)
    b = g.synthesis.render(styles, noise_mode="const")
    vec = g.synthesis.styles_to_vector(styles)
    c = g.synthesis.render(g.synthesis.vector_to_styles(vec, styles), noise_mode="const")
assert a.shape == (4, 1, 64, 64)
assert torch.allclose(a, b) and torch.allclose(a, c)
assert vec.shape == (4, g.synthesis.style_space_dim)
print("render(compute_styles(ws)) == forward; tách/gộp StyleSpace khớp; ảnh", tuple(a.shape))
# sửa một kênh style -> ảnh phải đổi
st2 = g.synthesis.vector_to_styles(vec + torch.eye(vec.shape[1])[5] * 3, styles)
with torch.no_grad():
    d = g.synthesis.render(st2, noise_mode="const")
assert (d - a).abs().max() > 1e-4
print("đổi 1 kênh StyleSpace làm ảnh đổi: OK")

# 5) encoder và discriminator
e = Encoder(img_res=64, num_ws=g.num_ws, **SMALL)
dnet = Discriminator(img_res=64, **SMALL)
img = torch.randn(4, 1, 64, 64)
ws_e, delta = e(img)
assert ws_e.shape == (4, g.num_ws, 512) and delta.abs().max() == 0
assert dnet(img).shape == (4, 1)
rec = g.synthesis(ws_e, noise_mode="const"); assert rec.shape == img.shape
print("encoder -> W+ ->generator ->ảnh:", tuple(rec.shape), "| delta khởi tạo = 0")

# 6) gradient bậc hai (R1 cho D, path length cho G) chạy được
xr = torch.randn(4, 1, 64, 64, requires_grad=True)
gr, = torch.autograd.grad(dnet(xr).sum(), xr, create_graph=True)
gr.square().sum().backward()
# bias của lớp cuối không ảnh hưởng gradient theo đầu vào nên không có grad; chỉ kiểm các trọng số
assert all(p.grad is not None for n, p in dnet.named_parameters() if n.endswith('weight') and 'out.' not in n)
wsr = g.broadcast(g.mapping(z)).detach().requires_grad_(True)
img_g = g.synthesis(wsr)
gp, = torch.autograd.grad((img_g * torch.randn_like(img_g)).sum(), wsr, create_graph=True)
gp.square().sum().backward(); assert g.synthesis.blocks[0].conv1.weight.grad is not None
print("R1 và path length (đạo hàm bậc hai) chạy được")

# 7) học được: thử khớp một batch nhỏ bằng encoder + generator đóng băng
for p in g.parameters(): p.requires_grad_(False)
tgt = g.synthesis(g.broadcast(g.mapping(torch.randn(4, 512))), noise_mode="const").detach()
opt = torch.optim.Adam(e.parameters(), 2e-3)
l0 = None
for it in range(60):
    ws_e, delta = e(tgt)
    loss = (g.synthesis(ws_e, noise_mode="const") - tgt).abs().mean() + 0.1 * e.delta_penalty(delta)
    opt.zero_grad(); loss.backward(); opt.step()
    l0 = loss.item() if l0 is None else l0
print(f"khớp batch nhỏ: loss {l0:.3f} -> {loss.item():.3f}"); assert loss.item() < l0
print("TẤT CẢ test_core ĐẠT")
