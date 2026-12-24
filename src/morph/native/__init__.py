"""Opt-in C++ and CUDA operators for Morph training and inference."""

import os
import sys
import sysconfig
import warnings
from hashlib import sha256
from pathlib import Path
from threading import Lock

from morph.performance import option


def _extension_name(backend, sources, build_config):
    # Concurrent JIT loads share a lock. A waiting rank loads the winner's
    # library directly, so incompatible builds must have distinct directories.
    fingerprint = sha256(repr(build_config).encode())
    for source in sources:
        fingerprint.update(source.read_bytes())
    return f"morph_native_{backend}_{fingerprint.hexdigest()[:16]}"


def _load_native(*, cuda: bool, cpu: bool) -> None:
    # Ordinary checkpoint/inference installations need no extension toolchain.
    import torch  # noqa: PLC0415
    from torch.utils import cpp_extension  # noqa: PLC0415

    if cuda and torch.version.cuda is None:
        raise RuntimeError("MORPH_NATIVE=cuda requires a CUDA build of PyTorch")
    if (
        cuda
        and not os.environ.get("TORCH_CUDA_ARCH_LIST")
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "Set TORCH_CUDA_ARCH_LIST to the target architecture when building "
            "MORPH_NATIVE=cuda without a visible CUDA device"
        )
    directory = Path(__file__).parent
    sources = [
        directory / "assignment.cpp",
        directory / "interpolation.cpp",
        directory / "muon.cpp",
        directory / "pair_bias.cpp",
        directory / "symmetric_edges.cpp",
    ]
    if not cpu:
        sources.clear()
    if cuda:
        sources.extend(
            [
                directory / "pair_bias.cu",
                directory / "symmetric_edges.cu",
                directory / "graph_modulation.cu",
            ]
        )
    build_config = (
        sysconfig.get_platform(),
        sys.implementation.cache_tag,
        torch.__version__,
        torch.version.git_version,
        torch.version.cuda,
        torch.compiled_with_cxx11_abi(),
        cpp_extension._get_cuda_arch_flags() if cuda else (),
    )
    cpp_extension.load(
        name=_extension_name(
            "cuda" if cuda else "cpu",
            [*sources, directory / "pair_bias.h", directory / "symmetric_edges.h"],
            build_config,
        ),
        sources=[str(source) for source in sources],
        extra_cflags=["/O2" if sys.platform == "win32" else "-O3"],
        extra_ldflags=["-framework", "Accelerate"] if sys.platform == "darwin" else [],
        extra_cuda_cflags=["-O3"] if cuda else None,
        with_cuda=cuda,
        is_python_module=False,
    )

    if cpu:
        # Schemas must exist before registering fake/autograd implementations.
        from morph.model.layers import attention, symmetric_edges  # noqa: PLC0415

        attention.register_native()
        symmetric_edges.register_native()


_lock = Lock()
_cpu_loaded = False
_cuda_loaded = False
_auto_failed = False


def _ensure_loaded(mode):
    """Build at most once per backend. Explicit requests surface build errors."""
    global _cpu_loaded, _cuda_loaded, _auto_failed  # noqa: PLW0603
    if mode not in {"auto", "cpu", "cuda", "1"}:
        raise ValueError("MORPH_NATIVE must be 0, cpu, cuda, 1 or auto")
    import torch  # noqa: PLC0415

    if torch.compiler.is_compiling():
        return False
    with _lock:
        if mode == "auto" and (_auto_failed or not torch.cuda.is_available()):
            return False
        cuda = mode == "cuda" or (mode != "cpu" and torch.cuda.is_available())
        if _cuda_loaded or (_cpu_loaded and not cuda):
            return True
        try:
            _load_native(cuda=cuda, cpu=not _cpu_loaded)
        except (ImportError, OSError, RuntimeError) as exc:
            if mode != "auto":
                raise
            _auto_failed = True
            warnings.warn(
                f"Morph native build unavailable, using PyTorch: {exc}",
                RuntimeWarning,
                stacklevel=3,
            )
            return False
        _cpu_loaded = True
        _cuda_loaded = cuda
        return True


def prepare_native():
    """Resolve requested operators before compilation or worker startup."""
    mode = option("NATIVE", "0")
    if mode != "0":
        _ensure_loaded(mode)


def cpu_enabled():
    mode = option("NATIVE", "0")
    return mode != "0" and (_cpu_loaded or _ensure_loaded(mode))


def cuda_enabled():
    mode = option("NATIVE", "0")
    return mode not in ("0", "cpu") and (
        _cuda_loaded or (_ensure_loaded(mode) and _cuda_loaded)
    )


def native_status():
    """Report the selected backend without triggering a build."""
    mode = option("NATIVE", "0")
    import torch  # noqa: PLC0415

    if mode == "0" or (
        mode == "auto" and (_auto_failed or not torch.cuda.is_available())
    ):
        return "off"
    if _cuda_loaded and mode != "cpu":
        return "cuda+cpu"
    return "cpu" if _cpu_loaded else f"{mode}-lazy"
