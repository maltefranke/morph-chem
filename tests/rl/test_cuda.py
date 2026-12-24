"""Small CUDA rollout/replay/update checks for both insertion heads."""

import os
from copy import deepcopy

import pytest
import torch

from morph.rl.config import TFPOConfig
from morph.rl.log_prob import action_log_probs
from morph.rl.run_tfpo import configure_rl_runtime
from morph.rl.sampling import forward_policy, rollout_trajectory
from morph.rl.tfpo import tfpo_step


@pytest.mark.parametrize("head", ["unimodal", "gmm"])
@pytest.mark.parametrize("chunk_size", [1, 3])
@pytest.mark.parametrize("mode", ["reference", "tfpo"])
def test_cuda_rollout_replay_and_update(
    model_factory, head, chunk_size, mode, monkeypatch
):
    if not torch.cuda.is_available():
        if os.environ.get("MORPH_REQUIRE_CUDA_TESTS") == "1":
            pytest.fail("CUDA was required but is unavailable")
        pytest.skip("CUDA allocation required")
    module, batch, _ = model_factory(head)
    monkeypatch.setenv("MORPH_PERFORMANCE", mode)
    configure_rl_runtime(seed=29)
    module.cuda()
    batch = tuple(mol.to("cuda") for mol in batch)
    cfg = TFPOConfig(
        num_integration_steps=4,
        group_size=2,
        update_passes=1,
        replay_chunk_size=chunk_size,
    )
    reference = deepcopy(module).requires_grad_(False).eval()
    torch.cuda.reset_peak_memory_stats()
    trajectory = rollout_trajectory(module, batch, cfg)
    for step in trajectory.steps:
        channels = action_log_probs(
            module, forward_policy(module, step.mol_t, step.t), step, cfg
        )
        torch.testing.assert_close(
            sum(channels.values()), step.logp_old, rtol=1e-5, atol=1e-4
        )

    def reward(_module, rollout):
        mol = rollout.mol_final
        geometry = mol.x.new_zeros(mol.num_graphs).scatter_add_(
            0, mol.batch, mol.x.square().sum(-1)
        )
        return mol.num_nodes_per_graph.float() + 0.01 * geometry, {}

    optimizer = torch.optim.Adam(module.model.parameters(), lr=1e-4)
    precisions = []
    backward = torch.autograd.backward

    def record_backward(*args, **kwargs):
        precisions.append(torch.get_float32_matmul_precision())
        return backward(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "backward", record_backward)
    info = tfpo_step(module, batch, cfg, optimizer, reward, ref_module=reference)
    torch.cuda.synchronize()
    assert set(precisions) == {"highest"}
    assert torch.get_float32_matmul_precision() == "highest"
    assert info["grad_norm"] > 0
    assert info["pass_1/ratio_mean"] == pytest.approx(1, abs=1e-4)
    assert info["pass_1/max_ratio_deviation"] < 0.002
    assert all(torch.isfinite(torch.tensor(value)) for value in info.values())
    print(
        f"CUDA {head}: device={torch.cuda.get_device_name()} "
        f"peak_MiB={torch.cuda.max_memory_allocated() / 2**20:.1f} "
        f"grad_norm={info['grad_norm']:.5g}",
        flush=True,
    )
