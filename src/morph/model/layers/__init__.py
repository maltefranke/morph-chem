"""Reusable nn building blocks.

Lower-level :class:`torch.nn.Module` pieces composed by the DiT backbones:
attention, feature/time/count embeddings, prediction heads, and GMM helpers.
"""

from importlib.util import find_spec

import torch

# Availability depends on the installation. Mode selection happens per call.
TRITON_AVAILABLE = (
    torch.version.cuda is not None
    and torch.cuda.is_available()
    and find_spec("triton") is not None
)
