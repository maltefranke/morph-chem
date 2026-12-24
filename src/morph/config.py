"""Shared OmegaConf resolver registration.

Importing this module registers Morph's custom resolvers. Registration is
idempotent so entry points and libraries can safely import it in any order.
"""

from omegaconf import OmegaConf

from morph.performance import resolve_performance


def trainer_workload(do_train: bool) -> str:
    """A fit keeps training operators for its later validation and prediction."""
    return "training" if do_train else "generation"


def _resolve_performance(do_train=None, option=None, default=None, *, _root_):
    """Resolve the same settings during Hydra composition and execution."""
    selection = resolve_performance(
        _root_.get("performance"), workload=trainer_workload(do_train)
    )
    return selection.preset if option is None else selection.option(option, default)


def register_resolvers() -> None:
    """Register the resolvers used by Morph's Hydra configurations."""
    resolvers = {
        "morph.performance": _resolve_performance,
        "oc.eval": eval,
        "len": len,
        "if": lambda condition, true, false: true if condition else false,
        "eq": lambda left, right: left == right,
    }
    for name, resolver in resolvers.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, resolver)


register_resolvers()
