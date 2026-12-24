"""Small reward registry for the initial molecular TFPO port."""

from morph.dataset.core.representation import Representation
from morph.rl.rewards.atom_number import N_ATOMS_SPEC, VALIDITY_GATE_SPEC, VALIDITY_SPEC
from morph.rl.rewards.common import share_valid_mols
from morph.rl.rewards.diversity import SCAFFOLD_DIVERSITY_SPEC
from morph.rl.rewards.vina_pocket import VinaPocketReward

REWARDS = {"n_atoms": N_ATOMS_SPEC, "validity": VALIDITY_SPEC}
WRAPPERS = {
    "validity_gate": VALIDITY_GATE_SPEC,
    "scaffold_diversity": SCAFFOLD_DIVERSITY_SPEC,
}


def build_reward(config, representation):
    """Build wrappers in declared order and reject incompatible representations."""
    if config["name"] == "vina_pocket_rank":
        if representation != Representation.MOLECULE:
            raise ValueError("Vina requires molecule representation")
        if any(
            options.get("enabled", False)
            for options in config.get("wrappers", {}).values()
        ):
            raise ValueError("Pocket rank reward includes its own gate and diversity")
        return VinaPocketReward(config)
    spec = REWARDS[config["name"]]
    supported = spec.supported_representations
    reward = spec.fn
    uses_validity = int(spec is VALIDITY_SPEC)
    for name, options in config.get("wrappers", {}).items():
        kwargs = dict(options)
        if not kwargs.pop("enabled", False):
            continue
        wrapper = WRAPPERS[name]
        uses_validity += int(wrapper in (VALIDITY_GATE_SPEC, SCAFFOLD_DIVERSITY_SPEC))
        supported = supported & wrapper.supported_representations
        reward = wrapper.make(reward, **kwargs)
    if representation not in supported:
        raise ValueError(f"Reward/wrappers do not support {representation}")
    return share_valid_mols(reward) if uses_validity > 1 else reward
