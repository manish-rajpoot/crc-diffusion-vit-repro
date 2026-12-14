"""Device policy: local CUDA GPU only. There is deliberately no CPU fallback."""
import os


class NoGpuError(RuntimeError):
    pass


def require_cuda():
    """Runtime check before any training or sampling starts: raises unless a CUDA GPU is available."""
    import torch

    if not torch.cuda.is_available():
        raise NoGpuError("CUDA GPU required: CPU fallback is disabled by project rules.")
    return torch.device("cuda")


CUBLAS_WORKSPACE = ":4096:8"


def set_determinism(on: bool) -> dict:
    """Optional deterministic mode; returns the settings actually in force (recorded in the ledger row).

    On: cuDNN deterministic (benchmark off), ``torch.use_deterministic_algorithms(True, warn_only=True)``,
    ``CUBLAS_WORKSPACE_CONFIG`` and the math attention kernel (flash / memory-efficient attention off). The environment variable only takes effect if it is set before cuBLAS
    is first used in the process, so callers set this at the very start of a run. ``warn_only`` means an
    operation without a deterministic kernel warns instead of failing, so bitwise reproducibility is
    still not guaranteed: report seed-to-seed spread either way.
    """
    import torch

    if on:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)
    torch.backends.cudnn.deterministic = bool(on)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(bool(on), warn_only=True)
    # Flash and memory-efficient attention have non-deterministic backward kernels; the math kernel is deterministic.
    torch.backends.cuda.enable_flash_sdp(not on)
    torch.backends.cuda.enable_mem_efficient_sdp(not on)
    return {"sdpa_flash": torch.backends.cuda.flash_sdp_enabled(),
            "sdpa_mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),"deterministic": bool(on), "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
