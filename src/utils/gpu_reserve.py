from __future__ import annotations

from typing import Dict, Any, List, Optional, Tuple

import torch


def get_cuda_free_total_memory(device: str = "cuda:0") -> Tuple[int, int]:
    if not torch.cuda.is_available():
        return 0, 0

    dev = torch.device(device)
    device_index = dev.index if dev.index is not None else torch.cuda.current_device()

    with torch.cuda.device(device_index):
        free_bytes, total_bytes = torch.cuda.mem_get_info()

    return int(free_bytes), int(total_bytes)


def get_gpu_memory_info(device: str = "cuda:0") -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {
            "total_gb": 0.0,
            "free_gb": 0.0,
            "used_gb": 0.0,
            "reserved_gb": 0.0,
            "allocated_gb": 0.0,
        }

    dev = torch.device(device)
    device_index = dev.index if dev.index is not None else torch.cuda.current_device()

    free_bytes, total_bytes = get_cuda_free_total_memory(device)
    reserved = torch.cuda.memory_reserved(device_index) / 1024**3
    allocated = torch.cuda.memory_allocated(device_index) / 1024**3

    total_gb = total_bytes / 1024**3
    free_gb = free_bytes / 1024**3
    used_gb = total_gb - free_gb

    return {
        "total_gb": float(total_gb),
        "free_gb": float(free_gb),
        "used_gb": float(used_gb),
        "reserved_gb": float(reserved),
        "allocated_gb": float(allocated),
    }


def reserve_gpu_memory(
    size_gb: int,
    device: str = "cuda:0",
    chunk_gb: int = 1,
    touch: bool = True,
) -> List[torch.Tensor]:
    if size_gb <= 0:
        return []

    if chunk_gb <= 0:
        raise ValueError("chunk_gb must be > 0")

    if not torch.cuda.is_available():
        print("[GPU] CUDA not available, skip reserve.")
        return []

    dev = torch.device(device)
    buffers: List[torch.Tensor] = []

    bytes_per_elem = 4  # float32
    chunk_bytes = chunk_gb * 1024**3
    chunk_elems = chunk_bytes // bytes_per_elem

    full_chunks = size_gb // chunk_gb
    remain_gb = size_gb % chunk_gb

    try:
        for _ in range(full_chunks):
            buf = torch.empty(chunk_elems, dtype=torch.float32, device=dev)
            if touch:
                buf.fill_(0)
            buffers.append(buf)

        if remain_gb > 0:
            remain_bytes = remain_gb * 1024**3
            remain_elems = remain_bytes // bytes_per_elem
            buf = torch.empty(remain_elems, dtype=torch.float32, device=dev)
            if touch:
                buf.fill_(0)
            buffers.append(buf)

        return buffers

    except RuntimeError as e:
        print(f"[GPU] Reserve failed on {device}: {e}")
        for b in buffers:
            del b
        buffers.clear()
        torch.cuda.empty_cache()
        raise


def release_gpu_memory(buffers: Optional[List[torch.Tensor]]) -> None:
    if buffers is None:
        return
    try:
        del buffers[:]
    except Exception:
        pass
    torch.cuda.empty_cache()


def resolve_reserve_size_gb(reserve_cfg: Dict[str, Any], logger=None, device: str = "cuda:0") -> int:
    if "size_gb" in reserve_cfg and reserve_cfg.get("size_gb") is not None:
        size_gb = int(reserve_cfg.get("size_gb", 0))
        if logger:
            logger.info(f"[GPU] Use fixed reserve size: {size_gb} GB")
        return max(size_gb, 0)

    auto_fraction = float(reserve_cfg.get("auto_fraction", 0.85))
    min_reserve_gb = int(reserve_cfg.get("min_reserve_gb", 0))
    max_reserve_gb = reserve_cfg.get("max_reserve_gb", None)
    keep_free_gb = float(reserve_cfg.get("keep_free_gb", 2.0))

    free_bytes, total_bytes = get_cuda_free_total_memory(device)
    free_gb = free_bytes / 1024**3
    total_gb = total_bytes / 1024**3

    target_gb = free_gb * auto_fraction
    target_gb = min(target_gb, max(0.0, free_gb - keep_free_gb))
    target_gb = int(target_gb)

    if max_reserve_gb is not None:
        target_gb = min(target_gb, int(max_reserve_gb))

    target_gb = max(target_gb, min_reserve_gb)

    if logger:
        logger.info(
            f"[GPU] Auto reserve enabled: total_gb={total_gb:.2f}, free_gb={free_gb:.2f}, "
            f"auto_fraction={auto_fraction:.2f}, keep_free_gb={keep_free_gb:.2f}, "
            f"resolved_size_gb={target_gb}"
        )
    return max(target_gb, 0)


def maybe_reserve_transition_gpu_memory(cfg: Dict[str, Any], logger=None, tag: str = "transition"):
    reserve_cfg = cfg.get("gpu_transition_reserve", {}) or {}
    enable = bool(reserve_cfg.get("enable", False))

    if not enable:
        if logger:
            logger.info(f"[GPU][{tag}] transition reservation disabled.")
        return None

    if not torch.cuda.is_available():
        if logger:
            logger.warning(f"[GPU][{tag}] CUDA not available, skip reservation.")
        return None

    device = str(reserve_cfg.get("device", "cuda:0"))
    chunk_gb = int(reserve_cfg.get("chunk_gb", 1))
    touch = bool(reserve_cfg.get("touch", True))

    if logger:
        logger.info(f"[GPU][{tag}] before reserve: {get_gpu_memory_info(device)}")

    size_gb = resolve_reserve_size_gb(reserve_cfg, logger=logger, device=device)
    if size_gb <= 0:
        if logger:
            logger.info(f"[GPU][{tag}] resolved reserve size <= 0, skip reservation.")
        return None

    if logger:
        logger.info(
            f"[GPU][{tag}] start reserving memory: size_gb={size_gb}, "
            f"chunk_gb={chunk_gb}, device={device}, touch={touch}"
        )

    buffers = reserve_gpu_memory(
        size_gb=size_gb,
        device=device,
        chunk_gb=chunk_gb,
        touch=touch,
    )

    if logger:
        logger.info(f"[GPU][{tag}] after reserve: {get_gpu_memory_info(device)}")
    return buffers


def maybe_release_transition_gpu_memory(buffers, cfg: Dict[str, Any], logger=None, tag: str = "transition"):
    reserve_cfg = cfg.get("gpu_transition_reserve", {}) or {}
    release_before_stage2 = bool(reserve_cfg.get("release_before_stage2", True))
    device = str(reserve_cfg.get("device", "cuda:0"))

    if buffers is None:
        return None

    if release_before_stage2:
        if logger:
            logger.info(f"[GPU][{tag}] releasing transition reserved memory before stage2...")
        release_gpu_memory(buffers)
        buffers = None
        if logger:
            logger.info(f"[GPU][{tag}] after release: {get_gpu_memory_info(device)}")
    else:
        if logger:
            logger.info(f"[GPU][{tag}] keep reserved memory during stage2.")

    return buffers

