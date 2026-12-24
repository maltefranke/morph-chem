"""Shared construction preserves training/inference checkpoint and loss contracts."""

from pathlib import Path

import pytest
import pytorch_lightning as pl
import torch
from hydra import compose, initialize_config_dir
from torch.utils.data import DataLoader

import morph.flow_matching.assignment as assignment
import morph.flow_matching.interpolation as interpolation
import morph.model.backbones.dit as dit
import morph.model.layers.attention as attention
import morph.model.layers.heads as heads
import morph.model.layers.symmetric_edges as symmetric_edges
from morph.dataset.core.atomic_data import ChemAtomicData
from morph.dataset.core.flow_matching_wrapper import train_collate_fn
from morph.dataset.core.insertion_targets import InsertionTargets
from morph.dataset.core.lightning_datamodule import (
    LightningDataModule,
    _collate_training_inputs,
)
from morph.dataset.core.vocab import Distributions, Vocab
from morph.flow_matching.interpolation import Interpolator
from morph.inference.module import InferenceModule, load_inference_weights
from morph.model.build import (
    build_model_metrics,
    build_model_module,
    prepare_model_data,
)
from morph.utils.metrics.tensor import DIST_N_BINS, RG_N_BINS


def _setup(representation="molecule", insertion_head="unimodal"):
    with initialize_config_dir(
        config_dir=str(Path(__file__).parents[2] / "configs"), version_base="1.1"
    ):
        cfg = compose(
            config_name="default",
            overrides=[
                f"representation={representation}",
                f"insertion_head={insertion_head}",
                "model.backbone.d_model=32",
                "model.backbone.num_layers=1",
                "model.backbone.nhead=4",
                "model.backbone.out_node_nf=16",
                "model.backbone.out_edge_nf=16",
                "model.head_node_adapter_dim=16",
                "model.head_edge_adapter_dim=16",
                "model.head_insertion_adapter_dim=16",
                "model.head_insertion_edge_dim=16",
                "model.backbone.ffn_multiple_of=8",
            ],
        )
    vocab = Vocab(["C", "N"], ["<NO_BOND>", "1"], ["0", "1"])
    empirical = Distributions(
        torch.tensor([0.8, 0.2]),
        torch.tensor([0.9, 0.1]),
        torch.tensor([0.95, 0.05]),
        torch.tensor([0.0, 0.0, 0.0, 0.5, 0.5]),
        2.0,
        pairwise_distance_histogram=torch.ones(2, 2, DIST_N_BINS),
        radius_of_gyration_histogram=torch.ones(RG_N_BINS),
    )
    data = prepare_model_data(cfg, vocab, empirical)
    return cfg, data


@pytest.mark.parametrize("representation", ["molecule", "pointcloud"])
def test_training_and_dataset_free_builds_share_checkpoint_buffers(representation):
    cfg, data = _setup(representation)
    training = build_model_module(
        cfg, data, metrics=build_model_metrics(data, train_smiles=["C"])
    )
    inference = build_model_module(cfg, data)
    inference.load_state_dict(training.state_dict(), strict=True)
    assert training.state_dict().keys() == inference.state_dict().keys()
    assert any(name.startswith("batch_metrics.") for name in training.state_dict())
    torch.testing.assert_close(
        data.empirical.atom_type_distribution, torch.tensor([0.8, 0.2])
    )
    torch.testing.assert_close(
        data.prior.atom_type_distribution, torch.tensor([0.5, 0.5])
    )


@pytest.mark.parametrize("use_ema", [True, False])
def test_prediction_module_has_one_network_with_matching_weights(tmp_path, use_ema):
    cfg, data = _setup()
    training = build_model_module(cfg, data).eval()
    with torch.no_grad():
        next(training.model_ema.parameters()).add_(0.01)
    checkpoint = tmp_path / "training.ckpt"
    torch.save({"state_dict": training.state_dict()}, checkpoint)
    cfg.model.module.use_ema_for_eval = use_ema
    inference = InferenceModule(cfg, data).eval()
    load_inference_weights(inference.model, checkpoint, use_ema=use_ema)
    expected = training.model_ema if use_ema else training.model
    assert not hasattr(inference, "model_ema")
    assert not hasattr(inference, "loss_accumulator")
    assert not hasattr(inference, "metrics")
    assert inference.weights == ("ema" if use_ema else "current")
    assert sum(p.numel() for p in inference.parameters()) == sum(
        p.numel() for p in expected.parameters()
    )
    # Buffers and all heads must match too, not just the embedding weights.
    torch.testing.assert_close(inference.model.state_dict(), expected.state_dict())


def _training_samples(data):
    interpolator = Interpolator(
        data.prior,
        optimal_transport="none",
        pre_align_iters=0,
        move_noise_scale=0.0,
        c_ins=1e6,
        c_del=1e6,
    )
    samples = []
    for source_count, target_count, time in [(3, 5, 0.0), (4, 4, 0.5)]:
        source = ChemAtomicData(
            torch.randn(source_count, 3),
            torch.zeros(source_count, dtype=torch.long),
            torch.zeros(source_count, dtype=torch.long),
        )
        target = ChemAtomicData(
            torch.randn(target_count, 3),
            torch.ones(target_count, dtype=torch.long),
            torch.zeros(target_count, dtype=torch.long),
        )
        samples.append(
            (*interpolator.interpolate_single(source, target, time), torch.tensor(time))
        )
    return samples


@pytest.mark.parametrize("accelerator", ["cpu", "gpu"])
def test_training_checkpoint_resumes_across_native_backends(
    tmp_path, monkeypatch, accelerator
):
    enabled = (
        attention.cuda_enabled() if accelerator == "gpu" else attention.cpu_enabled()
    )
    if not enabled:
        pytest.skip(f"Requires native operators for {accelerator}")
    cfg, data = _setup()
    cfg.model.module.ema_warmup_steps = 0
    # The fixture is our own full Lightning checkpoint, including OmegaConf.
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    def fit(epochs, checkpoint=None):
        torch.manual_seed(6723)
        module = build_model_module(cfg, data)
        loader = DataLoader(
            _training_samples(data), batch_size=2, collate_fn=train_collate_fn
        )
        trainer = pl.Trainer(
            accelerator=accelerator,
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_model_summary=False,
            enable_progress_bar=False,
            limit_val_batches=0,
            max_epochs=epochs,
            default_root_dir=tmp_path,
        )
        trainer.fit(module, train_dataloaders=loader, ckpt_path=checkpoint)
        assert trainer.global_step == epochs
        return trainer

    checkpoint = tmp_path / "reference.ckpt"
    with monkeypatch.context() as reference:
        reference.setattr(attention, "cpu_enabled", lambda: False)
        reference.setattr(attention, "cuda_enabled", lambda: False)
        reference.setattr(symmetric_edges, "cpu_enabled", lambda: False)
        reference.setattr(symmetric_edges, "cuda_enabled", lambda: False)
        reference.setattr(assignment, "cpu_enabled", lambda: False)
        reference.setattr(interpolation, "cpu_enabled", lambda: False)
        fit(1).save_checkpoint(checkpoint)
        expected = fit(2, checkpoint)
    actual = fit(2, checkpoint)

    # This includes current and EMA parameters, buffers, Muon momentum,
    # AdamW moments and both learning-rate schedules after the resumed step.
    torch.testing.assert_close(
        actual.lightning_module.state_dict(), expected.lightning_module.state_dict()
    )
    assert len(actual.optimizers) == len(actual.lr_scheduler_configs) == 2
    for got, want in zip(actual.optimizers, expected.optimizers, strict=True):
        assert got.state_dict()["param_groups"] == want.state_dict()["param_groups"]
        torch.testing.assert_close(
            got.state_dict()["state"], want.state_dict()["state"]
        )
    for got, want in zip(
        actual.lr_scheduler_configs, expected.lr_scheduler_configs, strict=True
    ):
        assert got.scheduler.state_dict() == want.scheduler.state_dict()


@pytest.mark.parametrize("factor", [False, True])
def test_model_compile_includes_only_enabled_insertion_head(monkeypatch, factor):
    monkeypatch.setattr(heads, "fast_training", lambda: factor)
    cfg, data = _setup()
    model = build_model_module(cfg, data).model
    state = model.state_dict()
    model.compile(backend="eager", dynamic=True)
    assert (model.ins_edge_head._compiled_call_impl is not None) is factor
    assert model.state_dict().keys() == state.keys()
    model.load_state_dict(state, strict=True)


@pytest.mark.parametrize("factor", [False, True])
def test_compact_embedding_preserves_predictions_and_gradients(monkeypatch, factor):
    monkeypatch.setattr(dit, "fast_training", lambda: factor)
    torch.manual_seed(87)
    cfg, data = _setup()
    module = build_model_module(cfg, data)
    mol, _, _, time = train_collate_fn(_training_samples(data))
    time = time.view(-1, 1)
    model = module.model
    embedding = model.embedding_backbone.edge_type_embedding
    inputs = tuple(model.parameters())

    def run(enabled):
        monkeypatch.setattr(dit, "fast_enabled", lambda: enabled)
        output = model(mol, time)
        loss = output["edge_type_head"].sum()
        return output, torch.autograd.grad(loss, inputs, allow_unused=True)

    expected = run(False)
    actual = run(True)
    torch.testing.assert_close(actual, expected)
    (_, edges, _), layout = model._embed_graph(mol, time)
    assert layout is not None
    assert edges.size(0) * 2 == mol.e.size(0)
    seen = []
    with model.backbone.pair_bias.edge_to_hidden.register_forward_hook(
        lambda _module, args, _output: seen.append(len(args[0]))
    ):
        model(mol, time)
    assert seen == [len(edges)]
    with embedding.register_forward_hook(lambda *_: None):
        assert model._embed_graph(mol, time)[1] is None
    with embedding.register_full_backward_hook(lambda *_: None):
        assert model._embed_graph(mol, time)[1] is None
    assert model._embed_graph(mol, time, edge_cond=edges)[1] is None
    embedding.projection[-1].p = 0.5
    assert model._embed_graph(mol, time)[1] is None


@pytest.mark.parametrize("head", ["unimodal", "gmm"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("prune", ["0", "1"])
@torch.inference_mode()
def test_deferred_edge_sampling_preserves_draws(monkeypatch, head, device, prune):
    # Isolate the two deferred decoding paths that retain the reference draw order.
    monkeypatch.setattr(
        "morph.model.lightning._sampling._can_reuse_embeddings", lambda model: False
    )
    if prune == "0":
        monkeypatch.setattr(
            "morph.model.lightning._sampling._can_prune_insertions", lambda head: False
        )
    monkeypatch.setattr(dit, "fast_enabled", lambda: True)
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(91)
    cfg, data = _setup(insertion_head=head)
    module = InferenceModule(cfg, data).eval().to(device)
    mol, *_ = train_collate_fn(_training_samples(data) * 8)
    mol = mol.to(device)
    rows = []
    decode = module.model.decode_edge_subset

    def record(h, features, distances, endpoints, subset, **kwargs):
        rows.append((len(subset), len(features)))
        return decode(h, features, distances, endpoints, subset, **kwargs)

    monkeypatch.setattr(module.model, "decode_edge_subset", record)

    def sample(mode, **kwargs):
        monkeypatch.setenv("MORPH_PERFORMANCE", "generation" if mode == "1" else "off")
        torch.manual_seed(741)
        out = module.sample((mol.clone(), None), 0, num_integration_steps=12, **kwargs)
        state = (
            torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
        )
        return out.unpack(), state

    expected, rng = sample("0")
    actual, next_rng = sample("1")
    # CUDA graph centering uses parallel floating-point sums. Keep strict
    # equality for every discrete field and for the generator state.
    tol = 2e-6 if device == "cuda" else 0.0
    torch.testing.assert_close(actual[0], expected[0], atol=tol, rtol=0)
    torch.testing.assert_close(actual[1:], expected[1:], atol=0, rtol=0)
    assert torch.equal(next_rng, rng)
    assert any(0 < selected < total for selected, total in rows)
    assert rows[-1][0] == rows[-1][1]  # Final schedule mass is one.
    rows.clear()
    callbacks = []
    sample("1", sampling_step_callback=callbacks.append)
    assert not rows
    assert len(callbacks) == 12
    for trace in callbacks:
        assert trace.preds["edge_type_head"].size(0) == trace.mol_t.e.numel()


@torch.inference_mode()
def test_shared_size_conditioning_requires_a_common_time():
    torch.manual_seed(94)
    cfg, data = _setup()
    model = InferenceModule(cfg, data).model.eval()
    mol, *_ = train_collate_fn(_training_samples(data) * 5)
    # Open the zero-initialized residuals so a wrong condition affects the output.
    for block in model.backbone.blocks:
        block.adaLN_modulation[-1].weight.normal_(std=0.04)
    rows = []
    with model.backbone.blocks[0].adaLN_modulation.register_forward_pre_hook(
        lambda _, args: rows.append(args[0].size(0))
    ):
        for t in (
            torch.tensor([[0.4]]).expand(mol.num_graphs, 1),
            torch.rand(mol.num_graphs, 1),
        ):
            full = model(mol, t, defer_edges=True)
            small = model(mol, t, defer_edges=True, prune_generation=True)
            for name in ("h_latent", "pos_head", "ins_rate_head", "do_sub_a_head"):
                torch.testing.assert_close(small[name], full[name])
    assert rows == [mol.num_graphs, mol.max_seqlen + 1, mol.num_graphs, mol.num_graphs]


@torch.inference_mode()
def test_compiled_bond_candidates_can_match_then_exceed_vocabulary(monkeypatch):
    # A small QM9 batch first selected exactly five edits, then 35. Only
    # Inductor exposed the accidental equality between these two dimensions.
    monkeypatch.setattr(dit, "fast_enabled", lambda: True)
    monkeypatch.setattr(dit, "fast_training", lambda: False)
    torch.manual_seed(124)
    cfg, data = _setup()
    model = InferenceModule(cfg, data).model.eval()
    layer = model.embedding_backbone.edge_type_embedding
    layer.emb = torch.nn.Embedding(5, layer.emb.embedding_dim)
    mol, *_ = train_collate_fn(_training_samples(data) * 8)
    out = model(
        mol,
        mol.x.new_tensor([0.4]).expand(mol.num_graphs, 1),
        defer_edges=True,
        prune_generation=True,
        lean_generation=True,
        token_tables=model.generation_tables(),
    )
    decode = torch.compile(model.decode_edge_subset, dynamic=True, fullgraph=True)
    for size in (5, 35, 17):
        subset = torch.arange(size)
        endpoints = mol.edge_index[:, out["edge_layout"][0][subset]]
        args = (out["h_latent"], *out["edge_inputs"], endpoints, subset)
        expected = model.decode_edge_subset(*args, defer_types=True)
        with torch._dynamo.config.patch(error_on_recompile=True):
            actual = decode(*args, defer_types=True)
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("head", ["unimodal", "gmm"])
@torch.inference_mode()
def test_lean_generation_reuses_tokens_and_defers_charges(monkeypatch, head):
    torch.manual_seed(713)
    monkeypatch.setenv("MORPH_PERFORMANCE", "generation")
    monkeypatch.setattr(dit, "fast_enabled", lambda: True)
    cfg, data = _setup(insertion_head=head)
    module = InferenceModule(cfg, data).eval()
    mol, *_ = train_collate_fn(_training_samples(data) * 5)
    model = module.model
    table = model.generation_tables()
    assert table is not None
    t = mol.x.new_tensor([0.4]).expand(mol.num_graphs, 1)
    regular = model(mol, t, defer_edges=True, prune_generation=True)
    lean = model(
        mol,
        t,
        defer_edges=True,
        prune_generation=True,
        lean_generation=True,
        token_tables=table,
    )
    assert "charge_head" not in lean
    for key in (
        "h_latent",
        "pos_head",
        "atom_type_head",
        "do_sub_a_head",
        "ins_rate_head",
    ):
        torch.testing.assert_close(lean[key], regular[key])
    subset = torch.arange(0, len(lean["edge_layout"][0]), 2)
    endpoints = mol.edge_index[:, lean["edge_layout"][0][subset]]

    def decode(output):
        return model.decode_edge_subset(
            output["h_latent"], *output["edge_inputs"], endpoints, subset
        )

    torch.testing.assert_close(decode(lean), decode(regular))
    monkeypatch.setattr(dit, "fast_training", lambda: True)
    torch.testing.assert_close(decode(lean), decode(regular))

    charges = []
    project = model.heads.project_one

    def record(name, rows):
        if name == "charge_head":
            charges.append(len(rows))
        return project(name, rows)

    monkeypatch.setattr(model.heads, "project_one", record)
    sample = module.sample((mol.clone(), None), 0, num_integration_steps=6)
    assert len(charges) == 1
    assert sample.c.shape == sample.a.shape
    assert torch.isfinite(sample.x).all()
    traces = []
    module.sample(
        (mol.clone(), None),
        0,
        num_integration_steps=3,
        sampling_step_callback=traces.append,
    )
    assert len(traces) == 3
    assert all("charge_head" in s.preds for s in traces)
    trajectories = module.sample(
        (mol.clone(), None), 0, num_integration_steps=3, return_traj=True
    )
    assert len(trajectories) == mol.num_graphs
    assert all(len(frames) == 4 for frames in trajectories)
    assert all(
        frame.c.shape == frame.a.shape for frames in trajectories for frame in frames
    )
    assert len(charges) == 1


def _bond_model(*, conditional=False):
    cfg, data = _setup()
    if conditional:
        cfg.model.module.model._target_ = (
            "morph.model.backbones.conditional_dit.ConditionalDiTBackboneWithHeads"
        )
        cfg.model.backbone._target_ = (
            "morph.model.backbones.conditional_dit.ConditionalDiTBackbone"
        )
        cfg.model.backbone.ctx_dim = 16
    cfg.model.backbone.out_edge_nf = 256
    cfg.model.head_edge_adapter_dim = 256
    return build_model_module(cfg, data).model, data


def test_fused_bond_readout_respects_hooks_and_norm_settings():
    model, _ = _bond_model()
    decoder = model.backbone.edge_output.output
    heads = model.heads
    layout = torch.tensor([0, 1, 0, 2, 1, 2])
    rows = torch.tensor([3, 0])

    def readout():
        return heads.bond_readout(decoder, layout, rows)

    decision, classes, pairs, eps = readout()
    adapter = heads.adapters[heads.head_adapter_keys["edge_type_head"]]
    assert classes is adapter.norm.weight
    assert decision is not classes
    torch.testing.assert_close(pairs, layout[rows])
    for layer in (decoder[2], decoder[3], adapter, adapter.norm, adapter.gate_value):
        with layer.register_forward_hook(lambda *_: None):
            assert readout() is None
        with layer.register_full_backward_hook(lambda *_: None):
            assert readout() is None
    adapter.norm.eps = eps * 2
    assert readout() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("conditional", [False, True])
def test_fused_bond_readout_supervised_forward_and_backward(monkeypatch, conditional):
    torch.manual_seed(402)
    monkeypatch.setattr(dit, "fast_training", lambda: True)
    monkeypatch.setattr(dit, "fast_enabled", lambda: True)
    monkeypatch.setenv("MORPH_PERFORMANCE", "training")
    model, data = _bond_model(conditional=conditional)
    model.cuda().train()
    mol, _, _, time = train_collate_fn(_training_samples(data))
    src, dst = mol.edge_index
    rows = (src < dst).nonzero(as_tuple=True)[0][::2].flip(0).cuda()
    mol.to_inplace("cuda")
    options = {}
    backbone = model.backbone
    if conditional:
        mol._substitution_rows = rows
        backbone = backbone.dit
    else:
        options["unique_class_edges"] = True
    time = time.view(-1, 1).cuda()
    original = dit.bond_readout_inputs
    seen = []

    def capture(x, norm, readout):
        seen.append(readout[2].numel())
        return original(x, norm, readout)

    monkeypatch.setattr(dit, "bond_readout_inputs", capture)
    decoder = backbone.edge_output.output
    adapters = model.heads.adapters
    keys = ("do_sub_e_head", "edge_type_head")
    weights = [*decoder.parameters()]
    for key in keys:
        weights.extend(adapters[model.heads.head_adapter_keys[key]].parameters())

    def run():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(mol, time, class_edges=rows, **options)
            logits = tuple(out[key].float() for key in keys)
        torch.testing.assert_close(out["class_edges"], rows)
        grad = torch.autograd.grad(sum(t.sum() for t in logits), weights)
        return logits + grad

    calls = []
    with decoder[2].register_forward_hook(lambda *_: calls.append(True)):
        reference = run()
    assert calls == [True]
    assert not seen
    actual = run()
    assert seen == [rows.numel()]
    for got, expected in zip(actual, reference, strict=True):
        error = (got.float() - expected.float()).norm()
        assert error <= 0.012 * expected.float().norm() + 1e-5


@pytest.mark.parametrize("same_order", [False, True])
def test_training_input_transfer_preserves_edge_order(monkeypatch, same_order):
    monkeypatch.setenv("MORPH_PERFORMANCE", "training")
    torch.manual_seed(191)
    _, data = _setup()
    items = _training_samples(data)
    for source, target, *_ in items:
        if not same_order:
            target.neighbor_list = target.neighbor_list.flip(0)
            target.edge_types = target.edge_types.flip(0)
        source.lambda_e_sub[::2] = 1.0
    orig = train_collate_fn(items)
    batch = _collate_training_inputs(items)
    src, dst = orig[0].edge_index
    active = ((src < dst) & (orig[0].lambda_e_sub.reshape(-1) > 0)).nonzero(
        as_tuple=True
    )[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        batch = tuple(item.pin_memory() for item in batch)
    result = LightningDataModule.transfer_batch_to_device(None, batch, device, 0)
    current, clean, *_ = result
    assert (current.edge_index.data_ptr() == clean.edge_index.data_ptr()) == same_order
    torch.testing.assert_close(current._substitution_rows, active.to(device))
    for before, after in zip(orig[:2], result[:2], strict=True):
        torch.testing.assert_close(before.edge_index, after.edge_index.cpu())
        torch.testing.assert_close(before.e, after.e.cpu())


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize(
    "condition",
    [
        None,
        "atom_count.AtomCountDiTBackboneWithHeads",
        "atom_count.FourierAtomCountDiTBackboneWithHeads",
        "logp.LogPDiTBackboneWithHeads",
    ],
)
def test_sparse_edge_class_loss_and_gradients(monkeypatch, positive, condition):
    torch.manual_seed(53)
    cfg, data = _setup()
    if condition:
        cfg.model.module.model._target_ = f"morph.model.finetune.{condition}"
        if condition.startswith("logp."):
            cfg.model.backbone._target_ = (
                "morph.model.backbones.conditional_dit.ConditionalDiTBackbone"
            )
            cfg.model.backbone.use_graph_cond = True
    module = build_model_module(cfg, data)
    module.log_dict = lambda *args, **kwargs: None
    batch = train_collate_fn(_training_samples(data) * 4)
    mol = batch[0]
    if condition:
        mol.target_n_atoms = mol.num_nodes_per_graph + 1
        mol.target_logp = torch.linspace(-1.0, 1.0, mol.num_graphs)
    src, dst = mol.edge_index
    mol.lambda_e_sub.zero_()
    if positive:
        mol.lambda_e_sub[(src - dst).abs() == 1] = 1.0
    rows = []
    head = module.model.heads.heads["edge_type_head"]

    def run(flag):
        monkeypatch.setenv("MORPH_PERFORMANCE", "training" if flag == "1" else "off")
        module.zero_grad(set_to_none=True)
        loss = module.shared_step(batch, 0)
        loss.backward()
        grads = {k: p.grad for k, p in module.model.named_parameters()}
        assert head.weight.grad is not None
        return loss.detach(), grads

    with head.register_forward_hook(lambda m, x, y: rows.append(len(y))):
        reference = run("0")
        torch.testing.assert_close(run("1"), reference)
    assert rows == [mol.e.numel() // 2, int((mol.lambda_e_sub > 0).sum()) // 2]


def test_cached_pair_layout_supervises_every_binary_decision(monkeypatch):
    torch.manual_seed(117)
    cfg, data = _setup()
    module = build_model_module(cfg, data)
    mol, clean, _, times = train_collate_fn(_training_samples(data))
    src, dst = mol.edge_index
    mol.lambda_e_sub.copy_((src - dst).abs() == 1)
    upper, inverse = dit.batched_triu_edge_layout(
        mol.edge_index, mol.batch, mol.num_nodes_per_graph
    )
    mol._training_upper, mol._training_inverse = upper, inverse
    rows = ((src < dst) & (mol.lambda_e_sub > 0)).nonzero().flatten()
    monkeypatch.setattr(dit, "fast_enabled", lambda: True)
    preds = module.model(mol, times.view(-1, 1), class_edges=rows)
    assert preds["full_to_triu"] is inverse
    delete = mol.lambda_del > 0

    def evaluate(mapping):
        # A custom layout may use a different logit order for the same graph.
        logits = torch.zeros(len(upper), requires_grad=True)
        outputs = dict(preds, do_sub_e_head=logits, full_to_triu=mapping)
        loss = module._substitution_losses(outputs, mol, clean, ~delete, delete, None)[
            "do_sub_e"
        ].values
        return torch.autograd.grad(loss.sum(), logits)[0]

    grad = evaluate(inverse)
    targets = mol.lambda_e_sub[upper]
    counts = mol.num_nodes_per_graph
    pairs = counts * (counts - 1) // 2
    expected = (0.5 - targets) / pairs[mol.batch[src[upper]]]
    assert (grad < 0).any()
    assert (grad > 0).any()
    assert (grad != 0).all()
    torch.testing.assert_close(grad, expected)
    torch.testing.assert_close(evaluate(len(upper) - 1 - inverse), grad.flip(0))


@pytest.mark.parametrize("insertion_head", ["unimodal", "gmm"])
def test_structured_training_batch_runs_forward_and_backward(
    insertion_head, monkeypatch
):
    monkeypatch.setenv("MORPH_PERFORMANCE", "training")
    torch.manual_seed(53)
    cfg, data = _setup(insertion_head=insertion_head)
    module = build_model_module(cfg, data)
    logged = []
    module.log_dict = lambda values, **kwargs: logged.append(values)
    forwards = []
    handle = module.model.register_forward_hook(lambda *args: forwards.append(None))
    batch = train_collate_fn(_training_samples(data))
    assert isinstance(batch[2], InsertionTargets)
    assert batch[2].num_nodes == 2
    seen = []
    with module.model.insertion_head.register_forward_pre_hook(
        lambda _, args: seen.append(args[0].size(0))
    ):
        loss = module.shared_step(batch, 0)
    targets = batch[2]
    rows = (
        targets.nearest_node_idx
        if insertion_head == "unimodal"
        else targets.spawn_node_idx
    )
    assert seen == [rows.numel()]
    assert seen[0] < batch[0].num_nodes
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        parameter.grad is not None
        for parameter in module.model.parameters()
        if parameter.requires_grad
    )
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in module.model.parameters()
        if parameter.grad is not None
    )
    standalone_gradients = {
        name: parameter.grad.clone()
        for name, parameter in module.model.named_parameters()
        if parameter.requires_grad
    }
    standalone_logs = module.loss_accumulator.log_dict()
    assert len(forwards) == len(logged) == 1

    # A fusion trainer owns its forward and may transform the predictions. A
    # zero residual preserves the reference values while proving gradients can
    # reach external parameters through the public objective.
    module.model.zero_grad(set_to_none=True)
    mols_t, _, _, times = batch
    predictions = module.model(mols_t, times.view(-1, 1))
    residual = torch.zeros_like(predictions["pos_head"], requires_grad=True)
    predictions["pos_head"] = predictions["pos_head"] + residual
    module.loss_accumulator.add_stat("previous_batch_only", 1.0)
    external_loss = module.loss_from_predictions(predictions, batch)
    assert len(forwards) == 2
    assert len(logged) == 1
    torch.testing.assert_close(external_loss, loss)
    torch.testing.assert_close(module.loss_accumulator.log_dict(), standalone_logs)
    external_loss.backward()
    assert torch.isfinite(residual.grad).all()
    assert torch.count_nonzero(residual.grad) > 0
    for name, parameter in module.model.named_parameters():
        if parameter.requires_grad:
            torch.testing.assert_close(parameter.grad, standalone_gradients[name])
    handle.remove()


@pytest.mark.parametrize("freeze_charges", [True, False])
@pytest.mark.parametrize("exclude_substitutions", [True, False])
def test_scaffold_charge_supervision_matches_inference_policy(
    freeze_charges, exclude_substitutions
):
    cfg, data = _setup()
    cfg.model.module._target_ = (
        "morph.model.finetune.scaffold.LightningModuleRatesScaffoldFinetune"
    )
    cfg.model.module.freeze_keep_charges = freeze_charges
    cfg.model.module.exclude_scaffold_from_sub_loss = exclude_substitutions
    module = build_model_module(cfg, data)
    assert not module._freeze_keep_positions
    assert not module._exclude_scaffold_from_x_loss
    interpolator = Interpolator(
        data.prior,
        optimal_transport="none",
        pre_align_iters=0,
        move_noise_scale=0.0,
        c_ins=1e6,
        c_del=1e6,
    )
    source = ChemAtomicData(
        torch.randn(4, 3),
        torch.zeros(4, dtype=torch.long),
        torch.zeros(4, dtype=torch.long),
    )
    target = source.clone()
    # The retained source charge may differ from the desired full-molecule charge.
    target.c = torch.ones(4, dtype=torch.long)
    mol_t, mol_1, insertion_targets = interpolator.interpolate_single(
        source, target, 0.5
    )
    mol_t.add_node_property("keep_mask", torch.tensor([True, True, False, False]))
    mol_t.lambda_del[-1] = 1.0
    batch = train_collate_fn([(mol_t, mol_1, insertion_targets, torch.tensor(0.5))])
    mol_t, _, _, times = batch
    predictions = module.model(mol_t, times.view(-1, 1))
    charge_logits = predictions["charge_head"]
    charge_logits.retain_grad()
    # The fresh coordinate readout predicts the already-clean input exactly;
    # introduce a known geometric error so a supervised loss has a gradient.
    coordinates = (
        predictions["pos_head"] + torch.tensor([0.2, -0.2, 0.1, -0.1])[:, None]
    )
    predictions["pos_head"] = coordinates
    coordinates.retain_grad()
    module.loss_from_predictions(predictions, batch).backward()

    # Scaffold coordinates are supervised even when their discrete losses are off.
    assert torch.all(coordinates.grad[:2].abs().sum(-1) > 0)

    gradients = charge_logits.grad.abs().sum(-1)
    if freeze_charges:
        assert torch.all(gradients[:2] == 0)
    else:
        assert torch.all(gradients[:2] > 0)
    assert gradients[2] > 0  # Decoration atoms always receive charge supervision.
    assert gradients[3] == 0  # Deletion targets never do.


@pytest.mark.skipif(not attention.cpu_enabled(), reason="Native C++ required")
def test_training_pair_packing_is_lossless_and_rejects_custom_edges():
    sizes = torch.tensor([0, 1, 3, 64, 7, 129])
    nodes = torch.arange(sizes.sum())
    batch = torch.arange(len(sizes)).repeat_interleave(sizes)
    src, dst = torch.where(
        (batch[:, None] == batch[None, :]) & (nodes[:, None] != nodes[None, :])
    )
    index = torch.stack((src, dst))
    a = (src + dst) % 4
    b = 65535 - a
    rate = ((src + dst) % 5).float() / 3
    select = ((src < dst) & (rate > 0)).nonzero(as_tuple=True)[0]

    def pack():
        return torch.ops.morph_native.pack_training_pairs(sizes, index, a, b, rate)

    packed, active = pack()
    assert packed.numel() == src.numel() + 3 * len(sizes)
    assert torch.equal(active, select)
    if attention.cuda_enabled():
        upper, inverse = dit.batched_triu_edge_layout(index, batch, sizes)
        unpacked = torch.ops.morph_native.unpack_training_pairs(
            packed.cuda(), len(sizes)
        )
        for got, ref in zip(unpacked, (index, a, b, rate, upper, inverse), strict=True):
            torch.testing.assert_close(got.cpu(), ref, rtol=0, atol=0)
    for tensor in (a, b, rate, index[0], index[1]):
        old = tensor[0].clone()
        tensor[0] += 1
        assert not pack()[0].numel()
        tensor[0] = old
    b.fill_(65536)
    assert not pack()[0].numel()
    b.zero_()
    rate.zero_()
    assert pack()[1].numel() == 0


@pytest.mark.skipif(not attention.cuda_enabled(), reason="Native CUDA required")
def test_training_pair_transfer_and_layout(monkeypatch):
    torch.manual_seed(711)
    monkeypatch.setenv("MORPH_PERFORMANCE", "training")
    _, data = _setup()
    items = _training_samples(data)
    for source, target, *_ in items:
        src, dst = source.neighbor_list.T
        source.edge_types.copy_((src + dst) % 3)
        target.edge_types.copy_((src + dst) % 4)
        source.lambda_e_sub.copy_(((src + dst) % 2).float())
    orig = train_collate_fn(items)
    batch = tuple(item.pin_memory() for item in _collate_training_inputs(items))
    assert batch[0]._packed_training_pairs.is_pinned()
    assert not batch[0].edge_index.is_pinned()
    current, clean, *_ = LightningDataModule.transfer_batch_to_device(
        None, batch, "cuda", 0
    )
    assert current.edge_index.data_ptr() == clean.edge_index.data_ptr()
    assert not hasattr(current, "_packed_training_pairs")
    for before, after in zip(orig[:2], (current, clean), strict=True):
        for key, value in before._data.items():
            torch.testing.assert_close(after[key].cpu(), value, rtol=0, atol=0)
    upper, inverse = dit.batched_triu_edge_layout(
        current.edge_index, current.batch, current.num_nodes_per_graph
    )
    assert torch.equal(current._training_upper, upper)
    assert torch.equal(current._training_inverse, inverse)
    items[-1][0].lambda_e_sub[0] += 1
    assert not hasattr(_collate_training_inputs(items)[0], "_packed_training_pairs")
