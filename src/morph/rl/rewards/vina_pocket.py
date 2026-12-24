"""Pocket TFPO adapter for the benchmark's Vina rank reward."""

from pathlib import Path

import torch

from morph.rl.pocket import restore_pocket_frame
from morph.scoring.client import ScoringClient


class VinaPocketReward:
    """One fixed pocket, one persistent CPU oracle, one result per rollout."""

    def __init__(self, config):
        self.group_size = int(config["group_size"])
        self.pocket_id = int(config["pocket_id"])
        self.client = ScoringClient(
            Path(config["python"]).expanduser(),
            {
                "receptor_pdbqt": str(Path(config["receptor_pdbqt"]).resolve()),
                "receptor": config.get("receptor"),
                "center": config["center"],
            },
            timeout=float(config.get("timeout", 600)),
        )
        self.center = torch.tensor(config["center"], dtype=torch.float32)
        self.last_rows = []

    def __call__(self, module, trajectory):
        """Restore receptor coordinates and score each complete rollout group."""
        original = trajectory.pocket_initial
        if original is None or not (original.pocket_id == self.pocket_id).all():
            raise ValueError("Vina oracle and rollout pocket IDs do not match")
        if not original.has_lig_center.all() or not torch.allclose(
            original.lig_center.cpu(),
            self.center.expand_as(original.lig_center),
            atol=1e-5,
            rtol=0,
        ):
            raise ValueError("Vina oracle and rollout receptor origins do not match")
        restored = restore_pocket_frame(
            trajectory, float(module.distributions.coordinate_std), receptor=True
        ).to("cpu")
        vocab = module.vocab
        mols = [
            graph.to_rdkit_mol(
                vocab.atom_tokens, vocab.edge_tokens, vocab.charge_tokens
            )
            for graph in restored.to_data_list()
        ]
        result = self.client.score(
            mols,
            group_size=self.group_size,
            protocol="reward_fixed30",
            minimize=False,
            reward_gate=True,
        )
        self.last_rows = result["rows"]
        rewards = torch.tensor(
            result["rewards"], dtype=torch.float32, device=trajectory.mol_final.x.device
        )
        return rewards, result["metrics"]

    def close(self):
        """Release CPU workers when the training run ends."""
        self.client.close()
