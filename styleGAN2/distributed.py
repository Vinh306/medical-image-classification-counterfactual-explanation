import os

import torch
import torch.distributed as dist


def init(backend=None, device="auto"):
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    use_cuda = torch.cuda.is_available() if device == "auto" else device.startswith("cuda")
    if use_cuda:
        torch.cuda.set_device(local)
        dev = torch.device("cuda", local)
    else:
        dev = torch.device("cpu")
    if world > 1:
        dist.init_process_group(backend=backend or ("nccl" if use_cuda else "gloo"))
    return dev, rank, world


def is_dist():
    return dist.is_available() and dist.is_initialized()


def all_reduce_mean_(t):
    if is_dist():
        dist.all_reduce(t)
        t /= dist.get_world_size()
    return t


def broadcast_params(modules, src=0):
    if not is_dist():
        return
    for m in modules:
        for t in list(m.parameters()) + list(m.buffers()):
            dist.broadcast(t.data, src=src)


def sync_grads(params):
    params = [p for p in params if p.grad is not None]
    if not params:
        return
    flat = torch.cat([p.grad.flatten() for p in params])
    all_reduce_mean_(flat)
    flat = torch.nan_to_num(flat, nan=0.0, posinf=1e5, neginf=-1e5)
    for p, g in zip(params, flat.split([p.numel() for p in params])):
        p.grad = g.reshape(p.shape)


def checksum(modules):
    return torch.stack([p.detach().double().sum() for m in modules for p in m.parameters()]).sum()


def assert_in_sync(modules, what=""):
    if not is_dist():
        return
    c = checksum(modules).reshape(1)
    gathered = [torch.zeros_like(c) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, c)
    vals = torch.cat(gathered)
    if (vals - vals[0]).abs().max() > 1e-3 * max(1.0, vals[0].abs().item()):
        raise RuntimeError(f"Các GPU lệch nhau {what}: {vals.tolist()}")


def barrier():
    if is_dist():
        dist.barrier()
