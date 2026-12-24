"""Scoped performance settings. Model discovery stays torch-free."""

from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import wraps

DEFAULT_MODE = "off"

_PRESETS = {
    "generation": {"NATIVE": "0", "COMPILE": "1", "VALIDATION_WORKERS": "4"},
    "training": {"NATIVE": "auto", "COMPILE": "1", "MUON_EXECUTION": "batched"},
    "tfpo": {"NATIVE": "auto", "COMPILE": "0"},
}
_REFERENCE = dict.fromkeys(("COMPILE", "NATIVE", "DENSE_INDEX", "FUSED_BROADCAST"), "0")
_OPTIONS = set().union(
    *_PRESETS.values(),
    _REFERENCE,
    {
        "ATTENTION_BACKEND",
        "COMPILE_DDP_OPTIMIZER",
        "COMPILE_FALLBACK",
        "FLASH_ATTN",
        "FORCE_MATH_SDP",
    },
)


@dataclass(frozen=True, slots=True)
class PerformanceConfig:
    """A resolved, picklable snapshot. No settings are saved in model weights."""

    mode: str
    workload: str = "training"
    overrides: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        """Reject unsupported modes before constructing a model."""
        if self.workload not in _PRESETS:
            raise ValueError(f"Unknown workload {self.workload!r}")
        if self.mode not in ("fast", "reference", "off"):
            raise ValueError(
                f"Unknown MORPH_PERFORMANCE={self.mode!r}. "
                "Choose fast, reference or off."
            )
        if self.option("ATTENTION_BACKEND", "sdpa") not in ("sdpa", "flex"):
            raise ValueError("MORPH_ATTENTION_BACKEND must be 'sdpa' or 'flex'")

    @property
    def preset(self):
        """Return the implementation selected for this workload."""
        return self.workload if self.mode == "fast" else self.mode

    def option(self, name, default=None):
        """Apply backend overrides unless the reference path was requested."""
        return _option(self.preset, self.overrides, name, default)


def _option(preset, overrides, name, default):
    if preset == "reference":
        return _REFERENCE.get(name, default)
    for key, value in overrides:
        if key == name:
            return value
    return _PRESETS.get(preset, {}).get(name, default)


class _Runtime(threading.local):
    def __init__(self):
        # Dynamo 2.9 guards the class defaults instead of the thread's values
        # if these attributes are declared on the class.
        self.select(None)

    def select(self, config):
        self.workload = config.workload if config else None
        self.preset = config.preset if config else None
        self.overrides = config.overrides if config else ()


_runtime = _Runtime()


def resolve_performance(mode=None, *, workload=None) -> PerformanceConfig:
    """Explicit selection, enclosing scope, environment, then library defaults."""
    if mode is None:
        mode = current_scope() or os.getenv("MORPH_PERFORMANCE", DEFAULT_MODE)
    if isinstance(mode, PerformanceConfig):
        if workload is not None and mode.workload != workload:
            return replace(mode, workload=workload)
        return mode
    if mode in _PRESETS:  # Legacy workload-specific environment values.
        workload, mode = mode, "fast"
    if mode in ("", "0"):
        mode = "off"
    if workload is None:
        workload = _runtime.workload or "training"
    overrides = tuple(
        (key, os.environ[f"MORPH_{key}"])
        for key in sorted(_OPTIONS)
        if f"MORPH_{key}" in os.environ
    )
    return PerformanceConfig(mode, workload, overrides)


@contextmanager
def performance_mode(mode=None, *, workload=None):
    """Temporarily select a mode on this thread, including nested calls."""
    previous = current_scope()
    config = resolve_performance(mode, workload=workload)
    _runtime.select(config)
    try:
        yield config
    finally:
        _runtime.select(previous)


def current_scope():
    """Return the explicit scope, if any, for binding to a model."""
    if _runtime.preset is None:
        return None
    mode = "fast" if _runtime.preset in _PRESETS else _runtime.preset
    return PerformanceConfig(mode, _runtime.workload, _runtime.overrides)


def configure_performance(
    workload: str, config: PerformanceConfig | None = None
) -> None:
    """Initialize a dedicated worker thread or process from its environment."""
    _runtime.select(resolve_performance(config, workload=workload))


def active_preset():
    if _runtime.preset is not None:
        return _runtime.preset
    mode = os.getenv("MORPH_PERFORMANCE", DEFAULT_MODE)
    return "training" if mode == "fast" else mode


def option(name, default=None):
    """Read a setting without materializing a config in a compiled forward."""
    if _runtime.preset is not None:
        return _option(_runtime.preset, _runtime.overrides, name, default)
    preset = active_preset()
    if preset == "reference":
        return _REFERENCE.get(name, default)
    return os.getenv(f"MORPH_{name}", _PRESETS.get(preset, {}).get(name, default))


def fast_training():
    return active_preset() == "training"


def fast_generation():
    return active_preset() == "generation"


def fast_enabled():
    return active_preset() in _PRESETS


def packed_cross_enabled():
    return fast_enabled() and not option("FORCE_MATH_SDP")


def with_performance(method):
    """Re-enter a model's settings when a caller uses it outside its scope."""

    @wraps(method)
    def call(self, *args, **kwargs):
        config = getattr(self, "_performance", None)
        if config is None or (
            _runtime.preset == config.preset and _runtime.overrides == config.overrides
        ):
            return method(self, *args, **kwargs)
        with performance_mode(config):
            return method(self, *args, **kwargs)

    return call


def generation_settings(device, compile_model, precision):
    """Apply CUDA defaults to pretrained generation without changing stored weights."""
    preset = active_preset()
    if preset == "reference":
        return False, precision
    if preset == "generation" and device == "cuda":
        import torch  # noqa: PLC0415

        if compile_model is None:
            from morph.model.layers import TRITON_AVAILABLE  # noqa: PLC0415

            compile_model = TRITON_AVAILABLE and option("COMPILE") != "0"
        if precision is None and torch.cuda.is_bf16_supported():
            precision = "bf16-mixed"
    return compile_model, precision


def report_performance(*, device, precision, compiled, deterministic=False, muon=None):
    """Report backend selection at startup, outside timed loops and JSON stdout."""
    preset = active_preset()
    if preset in (None, "off", "", "0") or os.getenv("RANK", "0") != "0":
        return
    import torch  # noqa: PLC0415

    from morph.model.layers import TRITON_AVAILABLE  # noqa: PLC0415
    from morph.native import native_status  # noqa: PLC0415

    cuda = str(device).split(":")[0] in ("cuda", "gpu") and torch.cuda.is_available()
    native = native_status()
    config = resolve_performance()
    workload = config.workload
    fields = [
        f"mode={config.mode}",
        f"workload={workload}",
        f"device={device}",
        f"precision={precision}",
        f"compile={int(compiled)}",
        f"native={native}",
    ]
    fallback = []
    attention = option("ATTENTION_BACKEND", "sdpa")
    training = workload == "training"
    if preset in _PRESETS and attention == "sdpa":
        if not cuda or torch.cuda.get_device_capability() != (8, 9):
            fallback.append("packed-attention-requires-sm89")
        elif not TRITON_AVAILABLE:
            fallback.append("triton-unavailable")
        elif str(precision) != "bf16-mixed":
            fallback.append("packed-attention-requires-bf16")
        elif training and deterministic:
            fallback.append("deterministic-attention")
        else:
            attention = "packed-if-supported"
    fields.append(f"attention={attention}")
    if preset in _PRESETS:
        packed_cross = cuda and TRITON_AVAILABLE and packed_cross_enabled()
        fields.append("cross=" + ("packed-if-supported" if packed_cross else "sdpa"))
    if training:
        fields.append(f"deterministic={deterministic}")
    if muon:
        fields.append(f"muon={muon}")
        if muon == "batched" and (deterministic or not cuda):
            fallback.append("torch-muon")
    if workload == "tfpo":
        fields.append("replay=" + ("sparse" if preset == "tfpo" else "dense"))
    defaults = _REFERENCE if preset == "reference" else _PRESETS[preset]
    overrides = [key for key, value in config.overrides if defaults.get(key) != value]
    if overrides:
        label = "ignored" if preset == "reference" else "overrides"
        fields.append(label + "=" + ",".join(overrides))
    if fallback:
        fields.append("fallback=" + ",".join(fallback))
    print("[morph] " + " ".join(fields), file=sys.stderr, flush=True)
