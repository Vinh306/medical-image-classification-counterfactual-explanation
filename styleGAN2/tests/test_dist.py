import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import torch
from styleGAN2 import distributed as dst

dev, rank, world = dst.init("gloo", "cpu")
assert world == 2

# 1) gộp gradient = trung bình giữa các GPU, NaN bị thay bằng 0
m = torch.nn.Linear(3, 2, bias=False)
m.weight.grad = torch.full((2, 3), 1.0 if rank == 0 else 3.0)
if rank == 1:
    m.weight.grad[0, 0] = float("nan")
dst.sync_grads(m.parameters())
expect = torch.full((2, 3), 2.0)       # (1 + 3) / 2
expect[0, 0] = 0.0                     # NaN lan qua all_reduce rồi bị nan_to_num đổi thành 0
assert torch.allclose(m.weight.grad, expect), m.weight.grad
if rank == 0: print("sync_grads: trung bình đúng, NaN -> 0")

# 2) broadcast: rank 1 nhận trọng số của rank 0
torch.manual_seed(rank)
a = torch.nn.Linear(4, 4)
dst.broadcast_params([a])
dst.assert_in_sync([a], "sau broadcast")                       # phải đạt
if rank == 0: print("broadcast_params + assert_in_sync (đồng bộ): đạt")

# 3) cố tình làm lệch -> assert_in_sync phải báo lỗi
if rank == 1:
    a.weight.data += 1.0
try:
    dst.assert_in_sync([a], "cố tình lệch")
    raise SystemExit(f"[rank {rank}] KHÔNG phát hiện được lệch!")
except RuntimeError:
    if rank == 0: print("assert_in_sync phát hiện lệch giữa các GPU: đạt")
dst.barrier()
