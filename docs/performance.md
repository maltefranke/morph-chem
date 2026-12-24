# Runtime and performance

See also [Slurm setup](slurm.md), [training](training.md), [inference](inference.md).

## Performance presets

Choose a mode when loading a model, in a Python scope or for the whole job.
The mode does not select the device.

| Mode | Behavior |
| --- | --- |
| `fast` | Selects optimized operations for training, generation or TFPO. |
| `reference` | Uses eager PyTorch and dense replay. Ignores inherited optimization flags. |
| `off` (default) | Keeps the existing settings for the entry point, including compilation. |

```python
import morph
from morph.inference import load_pretrained

fast = load_pretrained(weights_dir="weights", device="cuda", performance="fast")
with morph.performance_mode("reference"):
    reference = load_pretrained(weights_dir="weights", device="cuda")

fast.generate(n_mols=32, seed=42)
reference.generate(n_mols=32, seed=42)
```

An explicit argument or Hydra override takes priority over the current
scope, then `MORPH_PERFORMANCE`, then the default. Scopes nest on the current
thread. A loaded model keeps its mode when the scope ends. Imports can
happen in any order. Seeded generation restores the caller's Python, NumPy
and Torch random streams, including when a callback raises.

```bash
morph generate --performance fast --weights-dir weights --device cuda -o samples.sdf
python run.py performance=fast trainer=cuda trainer.trainer.devices=1 trainer.trainer.strategy=auto
python -m morph.rl.run_tfpo performance=fast rl.bundle=weights rl.device=cuda
```

The training launcher requires the source checkout. The generation and TFPO
commands work from an installed wheel. Fast training defaults to
`trainer.trainer.deterministic=false`. Set it to `warn` or `true` for
determinism checks. Strict checks can disable packed attention and batched
Muon. A fit keeps its training settings during validation. TFPO uses the
same settings for rollout and replay.

All modes accept the same checkpoints. They preserve batch size, step count
and training objectives. Precision, reduction order and the order of random
draws can change the results. The startup line on stderr reports the
selected backends. Individual layers check shapes, dtypes and device support.

### Custom code

In a custom loop, create and run the model in
`with morph.performance_mode("fast", workload="training"):`. Use
`workload="generation"` or `workload="tfpo"` for those loops. Keep custom
conditioning layers as ordinary PyTorch modules. Operations that would
bypass a custom projection or its hooks use the standard path. Independent
eligible operations can still use optimized kernels. For higher-order
gradients, use `reference` and PyTorch's math attention backend. Some Triton
backward kernels only support first derivatives.

### Conditional generation

Use the same setting for [pocket generation](evaluation.md#pocket-de-novo-crossdocked-100-pocket-protocol)
and [scaffold decoration](evaluation.md#scaffold-decoration-in-a-pocket-diffdec-evaluation).
Standalone evaluation in fast mode requests compilation and BF16 on
supported CUDA devices. Use `MORPH_COMPILE=0` to skip compilation and
`--precision 32-true` to run in FP32. Hydra jobs retain the configured
trainer precision. Start a fresh output directory when switching modes.
Pocket evaluation checks the mode, precision and compilation on resume.

## Faster supervised bond prediction and attention

Every upper-triangle pair contributes to the binary edit loss. Only
substitutions have a target bond type. Fast training stores those type
labels compactly and packs attention bias separately for each molecule.

## Compilation

| Setting | Behavior |
| --- | --- |
| `MORPH_COMPILE=0` | Disable compilation in training and lower-level generation entry points; useful for smoke tests or GPUs without native BF16. |
| Default compilation | In-place `nn.Module.compile(dynamic=True)` on current and EMA networks; lazy compilation preserves parameters, EMA references, and checkpoint keys. EMA runs without gradients in evaluation mode. |
| Pretrained inference | Without a preset, `load_pretrained()` starts eager with one network. Pass `compile_model=True` or use `morph generate --compile` to compile on first use. |
| `MORPH_COMPILE_DDP_OPTIMIZER=0` | Disable DDP compiler graph splitting. |
| `MORPH_COMPILE_FALLBACK=1` | Warn and fall back to eager on compiler failure, preserving model/optimizer state. |
| `MORPH_MUON_EXECUTION=native` | Use standard PyTorch Muon (the default), independently of model compilation. CPU BLAS and CUDA graph replay can load its optimizer state. |
| `MORPH_FUSED_BROADCAST=0` | Use native condition indexing, including for higher-order differentiation. Default CUDA training uses first-order Triton reductions over contiguous atom ranges: FP32/BF16 inputs, FP32 accumulation. CPU, inference, and other dtypes use native indexing. |
| `data.datamodule.num_workers.train=N` | Set data-loader workers per training process through a Hydra override. Budget workers across all GPU processes within the allocated CPU count. |

Numerical and memory considerations:

- Fused condition-gradient reduction changes summation order; training is not bitwise identical.
- Categorical embeddings project each category once per forward. Sampling gathers projections;
  training uses dense lookup and preserves independent per-token dropout. BF16 rounding can
  change trajectories. Sampling reuses known atom counts to avoid CUDA histograms.
- Pinned PyTorch 2.9 needs a compiled bias-gradient metadata correction across multiples-of-16
  sequence lengths. Tests cover outputs/gradients; native attention arithmetic is unchanged.
- Batches remain shuffled; no molecular bucketing. Training prefetch is one batch per worker.

## Optional C++ and CUDA training operators

Use `trainer=cuda` to require NVIDIA GPUs for training,
or `rl.device=cuda` for TFPO. For one GPU, add `trainer.trainer.devices=1`.
The `MORPH_NATIVE` setting controls the extension build. In particular,
`MORPH_NATIVE=cpu` runs the C++ data workers while a CUDA trainer keeps the
model, gradients and optimizer moments on the GPU.

A normal installation can use fast generation without building native
extensions. For training and TFPO, `fast` tries the native extension on
CUDA and warns once if it cannot build. The PyTorch implementation remains
available. Install the optional build dependencies with
`pip install "morph-chem[native]"` or `uv sync --locked --extra native` from
the repository. You also need a C++17 compiler and, for CUDA, a toolkit
compatible with your PyTorch build.

The first use builds the extension in PyTorch's cache. To prebuild it and
verify that both backends are available, run

```bash
MORPH_NATIVE=cuda python -c "from morph.native import prepare_native, native_status; prepare_native(); print(native_status())"
```

| `MORPH_NATIVE` | Execution |
| --- | --- |
| `0` (without a preset) | PyTorch and NumPy. Works on compiler-free installations. |
| `auto` | Try the C++ and CUDA extension on CUDA. Fall back to PyTorch on build failure. |
| `cpu` | C++ coordinate differences, token alignment, edge remapping and bond interpolation in data workers, plus C++ pair-bias scaling and symmetric edge features for CPU models. Also supports CPU data preparation for GPU training. |
| `cuda` | C++ data workers, CUDA pair-bias scaling and its backward pass, and CUDA assembly of symmetric edge features. |
| `1` | Selects the CUDA build when a CUDA device and CUDA Torch are available, and the CPU build otherwise. |

Explicit requests for `cpu`, `cuda` or `1` report build failures on first use. `TORCH_EXTENSIONS_DIR` selects the cache directory.
For shared GPU clusters, set `TORCH_CUDA_ARCH_LIST` to the compute capabilities
used by the job when prebuilding and when launching it.

## Optional FlashAttention acceleration

SDPA is the default for QM9/GEOM. Pair-biased DiT blocks do not use the optional
packed FlashAttention path; only custom components with unbiased attention can use it.

```bash
uv sync --locked --extra flash-attn
MORPH_FLASH_ATTN=1 python run.py
```

Building requires a CUDA toolkit/compiler compatible with Torch. The optional path
requires Ampere or newer; unsupported GPUs or missing packages fall back to SDPA.
Benchmark large/ragged workloads before enabling it. Compare molecules/second when
batch sizes differ, rather than milliseconds/step.

## Pair-bias architecture and compatibility

The geometry network computes pair/head bias from distance, bond features, and atom-pair
type once per forward. Each layer/head learns a multiplier initialized to one:
8 layers × 16 heads add 128 parameters. Multipliers can emphasize, suppress, or reverse
bias; they do not change geometry features. This architecture was selected on QM9;
its quality advantage on GEOM has not been measured.

Current YAML exposes no bias mode/depth switch. Scaling checkpoints load directly.
Legacy configs with `pair_bias_all_layers` but no mode retain shared bias. To rebuild
an old shared-bias model from current presets, match its original architecture:

```bash
python run.py +model.backbone.pair_bias_mode=shared \
  +model.backbone.pair_bias_all_layers=true
```

Use `false` for legacy first-layer-only checkpoints.

## ChEMBL3D attention comparison

**Historical experiment protocol; experiment launchers are not public recipes.**
`MORPH_ATTENTION_BACKEND=flex` selects differentiable, pair-biased CUDA FlexAttention
(FP32 bias capture for PyTorch 2.9 backward). Default `sdpa`, CPU behavior, parameters,
and checkpoint format are unchanged.

The three-day max100 run used explicit-H molecules capped at 100 total atoms and
recomputed statistics: source-count prior 3–105 versus unfiltered 3–146. This data
filter does not cap generated/intermediate states.

| Preflight stage | Rule |
| --- | --- |
| Attention comparison | Fresh SDPA/Flex/Flex/SDPA processes on one GPU; batch 80, accumulation 4; 64 warm-up + 128 measured microbatches; verify outputs, Q/K-normalization gradients, and learned-bias gradients. |
| Backend selection | Flex needs ≥5% throughput gain in both matched trials and <22 GiB reserved memory. Failed Flex retains checked SDPA; failed SDPA stops the job. |
| Integration check | Two-GPU smoke test: selected backend, generation, fifth-epoch saving. Native Muon after intermittent RTX 4090 optimizer-capture failures; model compilation enabled. |
| Run budget | 72 hours including preflight; reserve 45 minutes for shutdown. Validate each epoch; periodic/best checkpoints only every fifth epoch, plus `final.ckpt`. |

## ChEMBL3D recovery and batch sizing

On 2026-09-26, DDP compiler repartitioning failed after epoch 5 / step 11,515
(`tensor does not have a device`), followed by NCCL timeout. Recovery disabled DDP
compiler splitting, enabled eager fallback, and used a ten-minute DDP timeout.

A profiling run compared batch/accumulation 80/4, 160/2, 320/1 (effective batch 640
on two GPUs). Candidates needed finite losses/bias gradients and <20 GiB live
allocations in compiled and eager modes. Selection was checked by resuming the real
checkpoint for three short epochs on two GPUs before the long run continued.

Measured single-GPU result: compiled 320/1 reached **1714 molecules/s**, versus 951
for 80/4; peak live/reserved memory was 12.1/18.0 GiB. Eager 320/1 also passed
(17.5 GiB live). These are workload-specific observations, not throughput guarantees.
Checkpoint cadence remained every five epochs plus final.
