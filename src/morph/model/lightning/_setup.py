"""Model setup: compile, EMA, forward.

Mixin split out of :class:`morph.model.lightning.base.LightningModuleRates`.
"""

import torch

from morph.model.layers import TRITON_AVAILABLE
from morph.model.layers.attention import fix_efficient_attention_bias_metadata
from morph.native import prepare_native
from morph.performance import active_preset, option, with_performance
from morph.utils.checkpoints import canonicalize_state_dict, state_dict_for_module


class SetupMixin:
    @with_performance
    def compile(self):
        """Compile current and EMA models in place, unless MORPH_COMPILE=0.

        Both entry points use this setup. Compilation is lazy: training and
        inference acquire the appropriate graphs when first executed. In-place
        compilation keeps module identity, parameter references and state keys.
        """
        if self.is_compiled:
            return
        if option("COMPILE", "1") == "0" or (
            active_preset() in ("training", "generation") and not TRITON_AVAILABLE
        ):
            print("Model compilation disabled.")
            return
        print("Compiling current and EMA models (lazy; MORPH_COMPILE=0 disables).")
        prepare_native()
        if active_preset() != "generation":
            fix_efficient_attention_bias_metadata()
        for model in (self.model, self.model_ema):
            if model is not None:
                model.compile(dynamic=True)
        self.is_compiled = True

    def on_save_checkpoint(self, checkpoint):
        """Save portable parameter names independent of ``torch.compile``."""
        state_dict = checkpoint.get("state_dict")
        if state_dict is not None:
            checkpoint["state_dict"] = canonicalize_state_dict(state_dict)

    def on_load_checkpoint(self, checkpoint):
        """Adapt eager or compiled checkpoint keys to the current module."""
        state_dict = checkpoint.get("state_dict")
        if state_dict is not None:
            checkpoint["state_dict"] = state_dict_for_module(state_dict, self)
        # Lightning logs a microbatch counter. Rebase it when a resumed manual
        # run changes microbatch size/accumulation, preserving the update axis.
        if not getattr(self, "automatic_optimization", True):
            loop_state = (
                checkpoint.get("loops", {})
                .get("fit_loop", {})
                .get("epoch_loop.state_dict")
            )
            if loop_state is not None and "global_step" in checkpoint:
                loop_state["_batches_that_stepped"] = (
                    checkpoint["global_step"] * self.manual_gradient_accumulation_steps
                )

    def _get_model(self):
        """Return model or model_ema for inference based on use_ema_for_eval."""
        return (
            self.model_ema
            if self.use_ema_for_eval and self.model_ema is not None
            else self.model
        )

    def _update_ema(self):
        """Update EMA parameters: ema = decay * ema + (1 - decay) * model."""
        # In automatic optimization this hook runs just before Lightning marks
        # the optimizer step complete; manual optimization has already marked
        # both optimizer branches complete. Convert both cases to the same
        # one-based count of logical model updates.
        update_step = self._optimizer_update_step()
        if self.automatic_optimization:
            update_step += 1

        ema_decay = 0.0
        if update_step > self.ema_warmup_steps:
            ema_decay = float(self.ema_decay)
        if ema_decay and self.ema_decay_scheduler is not None:
            ema_decay = self.ema_decay_scheduler.get_decay(
                current_epoch=self.current_epoch,
            )
        with torch.no_grad():
            ema_tensors = getattr(self, "_ema_tensors", None)
            if ema_tensors is None:
                ema_params = tuple(self.model_ema.parameters())
                model_params = tuple(self.model.parameters())
                ema_buffers = tuple(self.model_ema.buffers())
                model_buffers = tuple(self.model.buffers())
                if len(ema_params) != len(model_params):
                    raise RuntimeError("EMA and training model parameter sets differ")
                if len(ema_buffers) != len(model_buffers):
                    raise RuntimeError("EMA and training model buffer sets differ")
                ema_tensors = (
                    ema_params,
                    model_params,
                    ema_buffers,
                    model_buffers,
                )
                self._ema_tensors = ema_tensors
            ema_params, model_params, ema_buffers, model_buffers = ema_tensors
            # One grouped multi-tensor recurrence instead of two launches per
            # parameter. A representative CPU transformer mix was ~22% faster;
            # CUDA benefits more from eliminating the Python/kernel-launch loop.
            if ema_decay == 0.0:
                torch._foreach_copy_(ema_params, model_params)
            else:
                torch._foreach_lerp_(ema_params, model_params, 1.0 - ema_decay)
            # Buffers are state rather than trainable weights; keep them exact,
            # including integer counters that cannot be averaged.
            if ema_buffers:
                torch._foreach_copy_(ema_buffers, model_buffers)

        if active_preset() == "training" and model_params and model_params[0].is_cuda:
            # A Python float makes Lightning copy a pageable host scalar to CUDA
            # and wait for the stream. A device fill stays asynchronous.
            ema_decay = model_params[0].new_full((), ema_decay, dtype=torch.float32)
        self.log(
            "ema/decay",
            ema_decay,
            on_step=True,
            on_epoch=False,
            prog_bar=False,
        )

    @with_performance
    def forward(self, *args, **kwargs):
        """Forward through the trainable model."""
        return self.model(*args, **kwargs)
