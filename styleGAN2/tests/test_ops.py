import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import torch
from styleGAN2 import ops

torch.manual_seed(0)
SG3 = os.environ.get("STYLEGAN3_DIR", "/home/claude/sg3")
oracle = None
if os.path.isdir(SG3):
    sys.path.insert(0, SG3)
    from torch_utils.ops import conv2d_resample as o_conv, upfirdn2d as o_up, bias_act as o_ba
    oracle = (o_conv, o_up, o_ba)
    f_o = o_up.setup_filter([1, 3, 3, 1])
    assert torch.allclose(f_o, ops.BLUR), "bộ lọc khác repo"
    print("bộ lọc khớp repo")

x = torch.randn(2, 6, 16, 16)
w3 = torch.randn(8, 6, 3, 3)
w1 = torch.randn(8, 6, 1, 1)

# 1) đường nhanh và đường chậm của up=2 phải cho cùng kết quả
for flip in (True, False):
    a = ops.conv2d_resample(x, w3, up=2, padding=1, flip_weight=flip, fused_up=True)
    b = ops.conv2d_resample(x, w3, up=2, padding=1, flip_weight=flip, fused_up=False)
    assert a.shape == (2, 8, 32, 32)
    print(f"up=2 nhanh vs chậm (flip={flip}): sai lệch lớn nhất {(a-b).abs().max():.2e}")
    assert torch.allclose(a, b, atol=1e-4)

# 2) down=2, kernel 3 và 1
for w in (w3, w1):
    y = ops.conv2d_resample(x, w, down=2, padding=w.shape[-1] // 2)
    assert y.shape == (2, 8, 8, 8), y.shape

# 3) nhóm (groups) cho modulated conv
xg = torch.randn(1, 3 * 6, 16, 16)
wg = torch.randn(3 * 8, 6, 3, 3)
a = ops.conv2d_resample(xg, wg, up=2, padding=1, groups=3, flip_weight=False, fused_up=True)
b = ops.conv2d_resample(xg, wg, up=2, padding=1, groups=3, flip_weight=False, fused_up=False)
print(f"up=2 groups=3: sai lệch {(a-b).abs().max():.2e}")
assert torch.allclose(a, b, atol=1e-4)

# 4) so với repo
if oracle:
    o_conv, o_up, o_ba = oracle
    for flip in (True, False):
        ref = o_conv.conv2d_resample(x=x, w=w3, f=f_o, up=2, padding=1, flip_weight=flip)
        mine = ops.conv2d_resample(x, w3, up=2, padding=1, flip_weight=flip)
        print(f"so với repo, up=2 flip={flip}: {(ref-mine).abs().max():.2e}")
        assert torch.allclose(ref, mine, atol=1e-4)
    ref = o_conv.conv2d_resample(x=x, w=w3, f=f_o, down=2, padding=1)
    mine = ops.conv2d_resample(x, w3, down=2, padding=1)
    print(f"so với repo, down=2 kernel3: {(ref-mine).abs().max():.2e}"); assert torch.allclose(ref, mine, atol=1e-4)
    ref = o_conv.conv2d_resample(x=x, w=w1, f=f_o, down=2)
    mine = ops.conv2d_resample(x, w1, down=2)
    print(f"so với repo, down=2 kernel1: {(ref-mine).abs().max():.2e}"); assert torch.allclose(ref, mine, atol=1e-4)
    ref = o_conv.conv2d_resample(x=xg, w=wg, f=f_o, up=2, padding=1, groups=3, flip_weight=False)
    mine = ops.conv2d_resample(xg, wg, up=2, padding=1, groups=3, flip_weight=False)
    print(f"so với repo, up=2 groups=3: {(ref-mine).abs().max():.2e}"); assert torch.allclose(ref, mine, atol=1e-4)
    b = torch.randn(6)
    ref = o_ba.bias_act(x, b, act="lrelu", gain=1.4, clamp=3.0)
    mine = ops.bias_act(x, b, act="lrelu", gain=1.4 / ops.SQRT2, clamp=3.0)
    print(f"so với repo, bias_act: {(ref-mine).abs().max():.2e}"); assert torch.allclose(ref, mine, atol=1e-5)
print("TẤT CẢ test_ops ĐẠT")
