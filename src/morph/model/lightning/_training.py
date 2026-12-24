"""Lightning training orchestration over the reusable molecular objective."""

from __future__ import annotations

from typing import TYPE_CHECKING

from morph.model.backbones.dit import DiTBackboneWithHeads
from morph.model.layers.heads import GMMInsertionHead, UnimodalInsertionHead
from morph.model.losses import FlowLossMixin
from morph.performance import active_preset
from morph.utils.graph_math import substitution_rows

if TYPE_CHECKING:
    import torch


class TrainingMixin(FlowLossMixin):
    """Run the standalone Morph forward, loss, and training diagnostics."""

    def shared_step(self, batch, batch_idx):
        """Predict once, compute the molecular objective, and log its terms."""
        if self.vocab.atom_tokens is None:
            raise ValueError(
                "vocab.atom_tokens must be supplied when constructing "
                "the training module."
            )

        mols_t, _, targets, t = batch
        # Resolve the Python graph-size bound outside a compiled forward.
        kwargs = {}
        compact = (
            self.training
            and active_preset() == "training"
            and isinstance(self.model, DiTBackboneWithHeads)
            and getattr(self.model.forward, "accepts_training_rows", False)
        )
        if (
            compact
            and type(self.model.insertion_head)
            in (UnimodalInsertionHead, GMMInsertionHead)
            and type(self)._insertion_content_loss
            is FlowLossMixin._insertion_content_loss
            and type(self).loss_from_predictions is FlowLossMixin.loss_from_predictions
        ):
            kwargs["insertion_rows"] = (
                targets.nearest_node_idx
                if self.insertion_head_mode == "unimodal"
                else targets.spawn_node_idx
            )
        if (
            compact
            and self.representation.requires_topology
            and self.model.heads.independent_adapters
            and type(self)._substitution_losses is FlowLossMixin._substitution_losses
            and type(self).loss_from_predictions is FlowLossMixin.loss_from_predictions
        ):
            # Only positive substitution labels enter class_loss. The binary
            # decision still supervises every pair. Worker-built indices avoid
            # a synchronizing CUDA nonzero before the compiled model.
            rows = getattr(mols_t, "_substitution_rows", None)
            if rows is None:
                rows = substitution_rows(mols_t.edge_index, mols_t.lambda_e_sub)
            kwargs["class_edges"] = rows
            if type(self.model) is DiTBackboneWithHeads:
                kwargs["unique_class_edges"] = True
        preds = self.model(
            mols_t, t.view(-1, 1), max_seqlen=mols_t.max_seqlen, **kwargs
        )
        loss = self.loss_from_predictions(preds, batch)
        self.log_dict(self.loss_accumulator.log_dict(), prog_bar=False)
        return loss

    def _automatic_training_step(self, batch, batch_idx):
        """Compute and log a loss for Lightning's automatic optimization."""
        loss = self.shared_step(batch, batch_idx)
        self._maybe_log_per_loss_grad_norms()
        self._log_training_loss(loss)
        return loss

    def _maybe_log_per_loss_grad_norms(self) -> None:
        """Log per-loss-term gradient norms at the configured cadence.

        Runs *before* Lightning calls ``loss.backward()``, leveraging
        ``retain_graph=True`` inside ``LossAccumulator.compute_grad_norms`` so
        the autograd graph survives for the actual backward pass. The
        ``.grad`` attributes on parameters are not touched, so this is safe to
        interleave with DDP's reducer (which only fires on
        ``loss.backward()``).
        """
        every = self.log_grad_norms_every_n_steps
        if every <= 0 or (self._optimizer_update_step() % every) != 0:
            return

        norms = self.loss_accumulator.compute_grad_norms(
            self.model.parameters(),
            granularity=self.grad_norms_granularity,
            use_weighted=False,
            apply_component_weights=False,
        )
        if not norms:
            return

        component_keys = {k for keys in self.LOSS_GROUPS.values() for k in keys}
        entries: dict[str, torch.Tensor] = {}
        for key, val in norms.items():
            prefix = "grad_norm" if key in component_keys else "grad_norm_group"
            entries[f"{prefix}/{key}"] = val.detach()

        self.log_dict(
            entries,
            on_step=True,
            on_epoch=False,
            prog_bar=False,
        )
