"""Best-effort PyTorch CUDA cache padding for LIBERO rollouts.

Padding is immediately made reclaimable by the *same* PyTorch process.
Not a GPU reservation or an isolation/security mechanism.
"""
import functools
import os
import torch

_depth = 0
_GIB = 1024 ** 3
_MIB = 1024 ** 2


def rollout_vram_guard(func):
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        global _depth
        if os.getenv("L2M_ROLLOUT_VRAM_GUARD", "0") != "1" or not torch.cuda.is_available() or _depth:
            return func(*args, **kwargs)

        _depth += 1
        padding = []
        device = torch.cuda.current_device()
        try:
            target = max(0, int(float(os.getenv("L2M_VRAM_TARGET_GIB", "19")) * _GIB))
            margin = max(0, int(float(os.getenv("L2M_VRAM_MARGIN_GIB", "3")) * _GIB))
            chunk_size = 128 * _MIB

            # Do not empty the cache here: the cache itself is what we want
            # to retain and reuse during the following forward passes.
            allocated_before = torch.cuda.memory_allocated(device)
            reserved_before = torch.cuda.memory_reserved(device)
            free, _ = torch.cuda.mem_get_info(device)
            to_pad = max(0, min(target - reserved_before, free - margin))

            while to_pad > 0:
                n = min(chunk_size, to_pad)
                try:
                    padding.append(torch.empty(n, device=device, dtype=torch.uint8))
                except torch.cuda.OutOfMemoryError:
                    print("[VRAM CACHE] Stopped padding after CUDA OOM; rollout will proceed", flush=True)
                    break
                to_pad -= n

            padded = sum(t.numel() for t in padding) / _GIB
            # Crucial difference from the previous guard: no active holding
            # tensors remain during inference. The caching allocator owns the
            # blocks and can give them back to L2M as soon as needed.
            padding.clear()
            allocated_after = torch.cuda.memory_allocated(device)
            reserved_after = torch.cuda.memory_reserved(device)
            free_after, _ = torch.cuda.mem_get_info(device)
            print(
                f"[VRAM CACHE] padded={padded:.2f} GiB | "
                f"allocated={allocated_before/_GIB:.2f}->{allocated_after/_GIB:.2f} GiB | "
                f"cached/reserved={reserved_after/_GIB:.2f} GiB | "
                f"device_free={free_after/_GIB:.2f} GiB",
                flush=True,
            )
            return func(*args, **kwargs)
        finally:
            padding.clear()
            # Do not call torch.cuda.empty_cache(): keeping cached blocks
            # across rollout/training lets the same process reuse them.
            _depth -= 1
    return wrapped
