"""Scoped settings, checkpoint compatibility and full bond supervision."""

# Delay imports to also test model discovery without the scientific stack.
# ruff: noqa: PLC0415
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from morph.performance import (
    active_preset,
    generation_settings,
    option,
    packed_cross_enabled,
    performance_mode,
    report_performance,
    resolve_performance,
)


@pytest.mark.parametrize("workload", ["training", "generation", "tfpo"])
def test_fast_resolves_without_side_effects(workload, monkeypatch):
    monkeypatch.setenv("MORPH_PERFORMANCE", "reference")
    monkeypatch.delenv("MORPH_COMPILE", raising=False)
    monkeypatch.setenv("MORPH_NATIVE", "cpu")
    before = os.environ.copy()
    assert active_preset() == "reference"
    with performance_mode("fast", workload=workload) as settings:
        assert active_preset() == workload
        assert option("COMPILE") == ("0" if workload == "tfpo" else "1")
        assert option("NATIVE") == "cpu"
        assert resolve_performance() == settings
        with performance_mode("reference"):
            assert option("NATIVE") == option("COMPILE") == "0"
        with pytest.raises(RuntimeError), performance_mode("off"):
            raise RuntimeError
        assert active_preset() == workload
        assert resolve_performance("off").preset == "off"
    assert active_preset() == "reference"
    assert os.environ == before


def test_compiled_calls_are_guarded_between_modes(monkeypatch):
    from morph.model.backbones.dit import ScopedModule

    monkeypatch.setenv("MORPH_PERFORMANCE", "off")
    monkeypatch.delenv("MORPH_DENSE_INDEX", raising=False)

    class Probe(ScopedModule):
        def forward(self, x):
            return x + (
                1
                if active_preset() == "training" and option("DENSE_INDEX", "1") == "1"
                else 0
            )

    class Wrapper(ScopedModule):
        def __init__(self):
            super().__init__()
            self.inner = Probe()

        def forward(self, x):
            return self.inner(x)

    # A compiled user loop reads the current scope on every invocation.
    probe = Probe()
    probe.compile(backend="eager", fullgraph=True)
    for mode, expected in (("fast", 1), ("reference", 0), ("fast", 1)):
        with performance_mode(mode):
            assert probe(torch.zeros(1)).item() == expected

    models = []
    for mode in ("fast", "reference"):
        with performance_mode(mode):
            model = Wrapper()
            model.compile(backend="eager", fullgraph=True)
            models.append(model)
    # Nested compiled modules must leave the caller's selection intact.
    with performance_mode("fast", workload="generation"):
        for module, expected in zip([*models, models[0]], [1, 0, 1], strict=True):
            assert module(torch.zeros(1)).item() == expected
            assert active_preset() == "generation"


def test_native_build_is_lazy_cached_and_optional(monkeypatch):
    from unittest.mock import Mock

    from morph import native

    load = Mock(side_effect=RuntimeError("compiler missing"))
    monkeypatch.setattr(native, "_load_native", load)
    for flag in ("_cpu_loaded", "_cuda_loaded", "_auto_failed"):
        monkeypatch.setattr(native, flag, False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("MORPH_NATIVE", raising=False)
    with performance_mode("fast"):
        load.assert_not_called()
        with pytest.warns(RuntimeWarning, match="compiler missing"):
            assert not native.cuda_enabled()
        assert not native.cpu_enabled()
        assert load.call_count == 1
    monkeypatch.setenv("MORPH_NATIVE", "cuda")
    with performance_mode("reference"):
        assert not native.cuda_enabled()
    with (
        performance_mode("fast"),
        pytest.raises(RuntimeError, match="compiler missing"),
    ):
        native.prepare_native()
    load.side_effect = None
    with performance_mode("fast"):
        assert native.cuda_enabled()
        assert native.cpu_enabled()
        native.prepare_native()
        assert load.call_count == 3
    with performance_mode("reference"):
        assert not native.cuda_enabled()
        assert not native.cpu_enabled()


def test_scopes_are_independent_and_worker_safe(monkeypatch):
    import pickle
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from morph.performance import configure_performance

    monkeypatch.setenv("MORPH_PERFORMANCE", "off")
    barrier = Barrier(2)

    def check(mode):
        with performance_mode(mode, workload="tfpo"):
            barrier.wait(timeout=10)
            return active_preset()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(check, ["fast", "reference"])) == ["tfpo", "reference"]
    with performance_mode("fast", workload="generation") as cfg:
        saved = pickle.dumps(cfg)
    with ThreadPoolExecutor(
        max_workers=1,
        initializer=configure_performance,
        initargs=("generation", pickle.loads(saved)),
    ) as pool:
        assert pool.submit(active_preset).result() == "generation"
    assert active_preset() == "off"


def test_hydra_override_beats_scope_and_environment(monkeypatch):
    from hydra import compose, initialize_config_dir

    import morph.config  # noqa: F401

    monkeypatch.setenv("MORPH_PERFORMANCE", "off")
    monkeypatch.delenv("MORPH_MUON_EXECUTION", raising=False)
    with (
        performance_mode("reference"),
        initialize_config_dir(
            config_dir=str(Path(__file__).parents[2] / "configs"), version_base="1.1"
        ),
    ):
        cfg = compose(config_name="default", overrides=["performance=fast"])
        assert cfg.trainer.trainer.deterministic is False
        assert cfg.model.module.optimizer_config.optimizer.execution == "batched"
        cfg.performance = None
        assert cfg.trainer.trainer.deterministic == "warn"
        assert cfg.model.module.optimizer_config.optimizer.execution == "native"


def test_generation_cuda_defaults_and_manual_precision(monkeypatch):
    monkeypatch.setenv("MORPH_PERFORMANCE", "generation")
    monkeypatch.setenv("MORPH_COMPILE", "1")
    monkeypatch.setattr("morph.model.layers.TRITON_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert generation_settings("cuda", None, None) == (True, "bf16-mixed")
    assert generation_settings("cuda", False, "32-true") == (False, "32-true")
    assert generation_settings("cpu", None, None) == (None, None)
    monkeypatch.setenv("MORPH_COMPILE", "0")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert generation_settings("cuda", None, None) == (False, None)
    monkeypatch.setenv("MORPH_PERFORMANCE", "reference")
    assert generation_settings("cuda", True, None) == (False, None)


def test_conditional_sampling_uses_cuda_defaults_and_explicit_precision(monkeypatch):
    from unittest.mock import Mock

    from morph.inference.generate import prepare_conditional_sampler

    monkeypatch.setattr("morph.model.layers.TRITON_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setenv("MORPH_PERFORMANCE", "generation")
    monkeypatch.setenv("MORPH_COMPILE", "1")
    module = Mock(is_compiled=False)
    assert prepare_conditional_sampler(module, "cuda:0") == "bf16-mixed"
    module.compile.assert_called_once_with()
    module.reset_mock()
    monkeypatch.setenv("MORPH_COMPILE", "0")
    assert prepare_conditional_sampler(module, "cuda", "32-true") == "32-true"
    assert prepare_conditional_sampler(module, "cpu") == "32-true"
    with pytest.raises(ValueError, match="requires a CUDA device"):
        prepare_conditional_sampler(module, "cpu", "bf16-mixed")
    monkeypatch.setenv("MORPH_PERFORMANCE", "reference")
    assert prepare_conditional_sampler(module, "cuda") == "32-true"
    module.compile.assert_not_called()


def test_runtime_settings_restored_after_failure(monkeypatch):
    from morph.utils.run_config import configure_runtime, runtime_scope

    monkeypatch.setenv("MORPH_FORCE_MATH_SDP", "1")
    monkeypatch.setenv("PL_GLOBAL_SEED", "123")
    before = torch.get_float32_matmul_precision()
    original = torch.backends.cuda.flash_sdp_enabled()

    def run():
        with performance_mode("fast"), runtime_scope(preserve_rng=True):
            configure_runtime(seed=42, diagnostics=True)
            assert not torch.backends.cuda.flash_sdp_enabled()
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        run()
    assert os.getenv("PL_GLOBAL_SEED") == "123"
    assert torch.get_float32_matmul_precision() == before
    assert torch.backends.cuda.flash_sdp_enabled() == original


def test_startup_reports_fallbacks(monkeypatch, capsys):
    monkeypatch.setenv("MORPH_PERFORMANCE", "training")
    monkeypatch.setenv("MORPH_ATTENTION_BACKEND", "sdpa")
    monkeypatch.setattr("morph.model.layers.TRITON_AVAILABLE", True)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
    kwargs = dict(device="cuda", precision="bf16-mixed", compiled=True, muon="batched")
    report_performance(**kwargs, deterministic="warn")
    report = capsys.readouterr()
    assert not report.out
    assert "attention=sdpa" in report.err
    assert "fallback=deterministic-attention,torch-muon" in report.err
    report_performance(**kwargs)
    assert "attention=packed-if-supported" in capsys.readouterr().err
    monkeypatch.setenv("RANK", "1")
    report_performance(**kwargs)
    assert not capsys.readouterr().err


def test_tfpo_math_override_also_disables_cross_kernel(monkeypatch):
    monkeypatch.setenv("MORPH_PERFORMANCE", "tfpo")
    monkeypatch.delenv("MORPH_FORCE_MATH_SDP", raising=False)
    assert packed_cross_enabled()
    monkeypatch.setenv("MORPH_FORCE_MATH_SDP", "1")
    assert not packed_cross_enabled()


def _fresh_process(mode, command, *args, **overrides):
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("MORPH_", "_MORPH_"))
    }
    env.update(MORPH_PERFORMANCE=mode, **overrides)
    subprocess.run(
        [sys.executable, "-c", command, *args],
        env=env,
        cwd=Path(__file__).parents[2],
        check=True,
        timeout=120,
    )


def test_generation_and_rl_can_share_an_interpreter():
    _fresh_process(
        "off",
        """
import sys
from morph.inference import load_pretrained
from morph.performance import active_preset, performance_mode
assert "torch" not in sys.modules
import morph.model.layers.kernels
import morph.rl.run_tfpo
import morph.rl.pocket_evaluation
import scripts.evaluate_scaffold_pocket
assert active_preset() == "off"
for workload in ("generation", "tfpo", "training"):
    with performance_mode("fast", workload=workload):
        assert active_preset() == workload
assert active_preset() == "off"
""",
    )


def _start_run(do_train):
    """Exercise real Hydra selection and stop before opening any datasets."""
    from unittest.mock import patch

    from hydra import compose, initialize_config_dir

    import run

    with initialize_config_dir(
        config_dir=str(Path(__file__).parents[2] / "configs"), version_base="1.1"
    ):
        cfg = compose(
            config_name="default",
            overrides=[
                "defaults=geom/scaffold_decoration",
                f"trainer.do_train={do_train}",
            ],
        )
    fast_training = do_train and os.getenv("MORPH_PERFORMANCE") == "fast"
    assert cfg.trainer.trainer.deterministic == (False if fast_training else "warn")
    optimizer = cfg.model.module.optimizer_config.optimizer
    assert optimizer.execution == ("batched" if fast_training else "native")
    with (
        patch.object(run, "configure_runtime", side_effect=StopIteration),
        pytest.raises(StopIteration),
    ):
        run.setup(cfg)
    assert optimizer.execution == ("batched" if fast_training else "native")


def test_prediction_only_run_uses_generation():
    _fresh_process(
        "fast",
        """
import os
from tests.model.test_performance import _start_run
from morph.performance import active_preset
_start_run(False)
assert active_preset() == "training"  # outer environment restored
""",
    )


def _check_training_mode(path):
    _start_run(True)
    from morph.inference import load_checkpoint
    from morph.model.backbones import dit
    from morph.performance import active_preset
    from tests.model.test_model_build import (
        _setup,
        _training_samples,
        build_model_module,
        train_collate_fn,
    )

    fast = os.environ["MORPH_PERFORMANCE"] == "fast"
    assert active_preset() == ("training" if fast else "reference")
    assert dit.fast_training() is fast
    assert dit.dense_index_enabled() is fast
    cfg, data = _setup()
    assert cfg.trainer.trainer.deterministic == (False if fast else "warn")
    model = build_model_module(cfg, data)
    load_checkpoint(model, path)
    model.log_dict = lambda *args, **kwargs: None
    torch.manual_seed(117)
    batch = train_collate_fn(_training_samples(data))
    mol = batch[0]
    src, dst = mol.edge_index
    mol.lambda_e_sub.copy_((src - dst).abs() == 1)
    predictions = {}

    def capture(module, inputs, outputs):
        predictions.update(outputs)
        outputs["do_sub_e_head"].retain_grad()

    with model.model.register_forward_hook(capture):
        loss = model.shared_step(batch, 0)
        loss.backward()
    upper = src < dst
    assert ("class_edges" in predictions) == fast
    grad = predictions["do_sub_e_head"].grad.flatten()
    grad = grad[predictions["full_to_triu"][upper] if fast else upper]
    assert len(grad) == sum(int(n) * (int(n) - 1) // 2 for n in mol.num_nodes_per_graph)
    assert (grad > 0).any()
    assert (grad < 0).any()
    assert (grad != 0).all()
    torch.save((loss.detach(), grad), path.with_suffix(".out"))


def test_training_modes_load_same_checkpoint_and_supervise_all_pairs(tmp_path):
    from tests.model.test_model_build import _setup, build_model_module

    torch.manual_seed(124)
    state = build_model_module(*_setup()).state_dict()
    outputs = []
    for mode in ("reference", "fast"):
        checkpoint = tmp_path / f"{mode}.ckpt"
        torch.save({"state_dict": state}, checkpoint)
        _fresh_process(
            mode,
            "import sys; from pathlib import Path; "
            "from tests.model.test_performance import _check_training_mode; "
            "_check_training_mode(Path(sys.argv[1]))",
            checkpoint,
            MORPH_NATIVE="0",
            MORPH_COMPILE="0",
        )
        outputs.append(torch.load(checkpoint.with_suffix(".out"), weights_only=True))
    torch.testing.assert_close(*outputs)
