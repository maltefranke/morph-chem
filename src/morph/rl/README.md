# Reinforcement learning with Morph

TFPO fine-tunes a pretrained Morph model using rewards on its generated molecules.
It samples groups of trajectories, scores their final molecules, and updates the
policy using rewards relative to the other trajectories in each group. The model
uses its production sampler; the chemistry scorer does not need to be differentiable.

There are two workflows:

| Task | What the model sees | Objective | Recipe |
| --- | --- | --- | --- |
| QM9 size generation | An unconditional source molecule | Generate larger valid molecules, with a penalty for repeated molecular identities | `rl/tfpo_qm9_natoms` |
| Pocket-conditioned ligand generation | A source ligand and a protein pocket | Improve affinity, molecular properties, and diversity while enforcing geometry checks | `rl/tfpo_pocket_vina` |

Run commands from the repository root, after setting up the repository environment
with `bash setup_env.sh`:

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src"
```

Pass `performance=fast` to the training command for the
[TFPO preset](../../../docs/performance.md#performance-presets). This enables
packed conditioning and sparse batched replay while keeping the policy eager.
Use `performance=reference` for dense replay with the same checkpoint.
Both modes leave the integration step count and reward configuration unchanged.

Training and model sampling normally run on an allocated GPU. Pocket scoring runs
on CPUs in a separate chemistry environment; see the [scoring README](../scoring/README.md).

Set `rl.tfpo.num_integration_steps=50` on the training command to use 50 steps
for both rollout and replay. The recipes default to 100.

To replay four saved states per model call, add `rl.tfpo.replay_chunk_size=4`.
The default `1` uses the least memory. Increase this separately from rollout
batch size and group size. Larger rollout batches need more memory.

## QM9: optimize molecular size

Use the released explicit-hydrogen QM9 bundle. Its saved configuration, vocabulary,
and source distribution allow RL without downloading the QM9 training dataset.
If the bundle is missing, download it first:

```bash
morph models download qm9-explicit-h --epoch 1500 --local-dir assets/model_ckpts
```

Run size optimization and evaluate the initial and selected policies afterward:

```bash
python -m morph.rl.run_tfpo --config-name rl/tfpo_qm9_natoms \
  rl.bundle=assets/model_ckpts/qm9/explicit_h rl.bundle_epoch=1500 \
  rl.lr=1e-5 rl.device=cuda rl.wandb.enabled=false \
  rl.evaluation.enabled=true rl.evaluation.include_initial=true \
  hydra.run.dir=outputs/qm9_tfpo
```

The recipe runs 3,000 updates with 128 rollouts, groups of 8, 100 integration
steps, two update passes, and reference KL regularization. The example explicitly
uses `lr=1e-5`, which passed the released-model smoke checks; the recipe retains
the published `1e-4`. For a short check, append
`rl.n_updates=3 data.datamodule.batch_size.test=16 rl.evaluation.enabled=false`.

The reward counts **all explicit atoms, including hydrogens**, gates on RDKit
validity, and discounts repeated canonical SMILES. The atom cap is 100. Evaluation
uses ordinary sampling without RL exploration or the training diversity penalty,
and reports validity, atom counts, uniqueness, and fingerprint diversity.

Outputs include `tfpo.pt` (final), `tfpo_best.pt` (selected using smoothed reward),
`model_config.yaml`, and `training_summary.json`. With evaluation enabled,
`eval_initial/results.json` and `eval_best/results.json` contain the comparison.

## Pocket-conditioned: optimize ligands for one target

Use the portable pocket bundle and the staged 100-pocket CrossDocked benchmark:

- Supply a portable bundle from your trained pocket model. Replace
  `path/to/pocket-bundle` below with its directory. The 100 benchmark prompts
  come from the processed cache or `morph.scoring.data --prompts`.
- Benchmark: `data/crossdocked_benchmark/manifest.json`, pocket prompts, reference
  ligands, full receptors, and prepared receptors. Build it once with
  [data staging](../../../docs/evaluation.md#pocket-de-novo-crossdocked-100-pocket-protocol);
  it is a prerequisite for every command below.
- Install the [optional scoring environment](../scoring/README.md#inputs-and-environment).
  Use `rl.reward.python` to choose a different Python interpreter.

The model receives the pocket crop, while Vina scores against the full receptor.
The manifest binds each pocket to its receptor and coordinate origin.

### 1. Check the scorer on reference ligands

Follow the [reference-ligand validation command](../scoring/README.md#validate-the-reference-ligands-table-13).
This reproduces Table 13 using one dataset ligand per pocket. It checks the
scoring pipeline before evaluating either model. The validated means are
Vina Score **−6.35034** and Vina Min **−6.69365**, over all 100 pockets.

### 2. Evaluate the pretrained Morph model

Use the [sampling and scoring commands](../scoring/README.md#evaluate-generated-ligands)
to evaluate the pretrained model before fine-tuning.

### 3. Fine-tune for a pocket

For direct execution on an allocated GPU, optimize pocket 8:

```bash
python -m morph.rl.run_tfpo --config-name rl/tfpo_pocket_vina \
  rl.bundle=path/to/pocket-bundle rl.pocket.id=8 rl.device=cuda \
  hydra.run.dir=outputs/pocket_008_rl
```

The recipe uses 250 updates, 32 rollouts in one group, 100 integration steps,
one update pass, learning rate `3e-6`, and KL coefficient zero. It starts from
the pretrained bundle; one run learns one pocket-specific policy.

The reward combines within-group ranks of size-normalized Vina affinity (55%),
QED (15%), normalized synthetic accessibility (15%), diversity (10%), and geometry
(5%). Chemical validity and geometry gate the reward; failed molecules keep an
explicit failure reward. See the [scoring README](../scoring/README.md#how-scoring-connects-to-rl)
for the distinction between the training reward and reported benchmark scores.

The recipe saves **final `tfpo.pt`** after the requested budget and separately
selects **guarded best `tfpo_best.pt`** by guarded affinity. Average rank
reward does not measure absolute affinity improvement, so selection maximizes
an EMA of **negative raw Vina Score** among scoring/gate survivors. A batch is
eligible only when at least 30% of attempts survive and their mean pairwise
RDKFingerprint Tanimoto similarity is at most 0.80. The EMA uses beta 0.9; the
first 20 updates warm it up, and the first possible save is after update 21.
Ineligible batches leave the EMA unchanged; only a strict improvement saves.
Missing or nonfinite guard diagnostics are rejected rather than bypassing a guard.

This reuses training measurements and does not add rollouts or Vina calls during
training. A batch's pre-update measurements select
the **post-update weights**; checkpoint metadata records both update numbers.
Selection does not stop training. If nothing qualifies, only final is saved and
`training_summary.json` records `no_eligible_checkpoint`; final is never relabeled
as guarded best. Set `rl.save_best=null` for a final-only direct run.

Evaluate the selected checkpoint on independent samples alongside the final policy.

### 4. Evaluate the RL policy with the same benchmark scorer

```bash
python -m morph.rl.pocket_evaluation --bundle path/to/pocket-bundle --ids 8 \
  --checkpoint outputs/pocket_008_rl/tfpo.pt \
  --output outputs/pocket_008_rl_eval

python -m morph.scoring.evaluate --samples outputs/pocket_008_rl_eval \
  --python .venv-scoring/bin/python --workers 4
```

Compare this with pocket 8 in the pretrained baseline. `pocket_evaluation.py`
handles sampling and saving; `scoring/evaluate.py` measures those saved molecules.
Use the same sample count, seed, integration steps, and scoring protocol for both.
To evaluate guarded best manually, repeat these commands with `tfpo_best.pt` and
a separate output directory, after checking that selection produced a checkpoint.

## Configuration and saved policies

Bundle configuration controls the model architecture and molecular representation.
RL overrides control rollout steps, atom cap, exploration, and optimization. Keep
the matching bundle assets when loading an RL checkpoint. Saved policies support
restarting from weights; exact optimizer, RNG, and reward-memory resume is not
implemented. W&B logging is optional through `rl.wandb.*`.

The shared training code is in `sampling.py`, `log_prob.py`, and `tfpo.py`;
`selection.py` implements checkpoint selection without changing the reward.
`run_tfpo.py` constructs the policy and reward; `rewards/vina_pocket.py` restores
receptor coordinates and calls the CPU scorer. Regression checks live in
[`tests/rl`](../../../tests/rl):

```bash
python -m pytest tests/rl -q
```
