"""Tiny real DiT fixtures; no datasets, checkpoints or accelerator required."""

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

import morph.config  # noqa: F401
from morph.dataset.core.atomic_data import ChemBatch, batch_from_flat
from morph.dataset.core.vocab import Distributions, Vocab
from morph.model.build import build_model_module, prepare_model_data
from morph.rl.tfpo import prepare_policy
from morph.utils.metrics.tensor import DIST_N_BINS, RG_N_BINS


@pytest.fixture
def model_factory(monkeypatch):
    monkeypatch.setenv("MORPH_COMPILE", "0")
    monkeypatch.setenv("PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))

    def build(head="unimodal"):
        torch.manual_seed(29)
        with initialize_config_dir(
            config_dir=str(Path(__file__).resolve().parents[2] / "configs"),
            version_base="1.1",
        ):
            cfg = compose(
                config_name="rl/tfpo_qm9_natoms",
                overrides=[
                    f"insertion_head={head}",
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
                    "data.preprocess_workers=0",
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
        module = prepare_policy(build_model_module(cfg, data), use_ema=False)
        module.integrator.max_atoms = 10
        module.integrator.num_integration_steps = 4
        graphs = []
        for size in (3, 4, 3, 4):
            edge_index = torch.stack(torch.where(~torch.eye(size, dtype=torch.bool)))
            graph = batch_from_flat(
                torch.randn(size, 3),
                torch.zeros(size, dtype=torch.long),
                torch.zeros(size, dtype=torch.long),
                torch.zeros(edge_index.shape[1], dtype=torch.long),
                edge_index,
                torch.zeros(size, dtype=torch.long),
                num_graphs=1,
            )
            graphs.extend(graph.to_data_list())
        batch = ChemBatch.from_data_list(graphs)
        return module, (batch, batch.clone()), cfg

    return build
