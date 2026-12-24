"""Score independent replay decisions in a single disjoint graph batch."""

from copy import copy
from dataclasses import dataclass, field, fields, replace

import torch

from morph.dataset.core.insertion_data import InsertedAtoms
from morph.dataset.core.insertion_targets import BondsBetweenInserted, BondsToExisting
from morph.flow_matching.integration import RateIntegrator
from morph.flow_matching.sampling_step import (
    InsertionStepTrace,
    IntegrationStepTrace,
    ScheduleStepMasses,
)
from morph.flow_matching.schedules import (
    BetaSchedule,
    CubicSchedule,
    FastPowerSchedule,
    LinearSchedule,
    SmoothstepSchedule,
)
from morph.model.backbones.dit import DiTBackboneWithHeads
from morph.model.finetune.pocket.pocket_context import (
    PocketConditionalDiTBackboneWithHeads,
)
from morph.model.layers.heads import (
    GMMInsertionHead,
    MultiHeadModule,
    UnimodalInsertionHead,
)
from morph.rl.log_prob import action_log_probs
from morph.rl.sampling import StepData, _stack_replay_inputs, replay_forward
from morph.utils.graph_math import batched_triu_edge_layout


def _merge_insertions(entries):
    if not entries:
        return None
    spawns, existing, between = [], [], []
    inserted = 0
    for shift, item in entries:
        spawns.append(item.spawn_node_idx + shift)
        b = item.bonds_to_existing
        if b is not None:
            existing.append(
                (
                    b.spawn_idx + shift,
                    b.existing_idx + shift,
                    b.inserted_idx + inserted,
                    b.bond_type,
                )
            )
        b = item.bonds_between_inserted
        if b is not None:
            between.append(
                (
                    b.spawn_src_idx + shift,
                    b.spawn_dst_idx + shift,
                    b.src_idx + inserted,
                    b.dst_idx + inserted,
                    b.bond_type,
                )
            )
        inserted += item.spawn_node_idx.numel()

    def merge(cls, rows):
        return cls(*(torch.cat(x) for x in zip(*rows, strict=True))) if rows else None

    atoms = InsertedAtoms(
        *(
            torch.cat([getattr(item.clean_atoms, k) for _, item in entries])
            for k in ("x", "a", "c")
        )
    )
    return InsertionStepTrace(
        torch.cat(spawns),
        atoms,
        merge(BondsToExisting, existing),
        merge(BondsBetweenInserted, between),
    )


def _combine_steps(steps):
    if len(steps) == 1:
        # Keep replay-only metadata off the original rollout snapshot.
        return replace(steps[0], mol_t=copy(steps[0].mol_t))
    mol = _stack_replay_inputs([s.mol_t for s in steps])
    shift = 0
    edges, insertions = [], []
    for s in steps:
        edges.append(s.trace.edge_index + shift)
        if s.trace.insertion is not None:
            insertions.append((shift, s.trace.insertion))
        shift += s.mol_t.num_nodes
    trace = IntegrationStepTrace(
        edge_index=torch.cat(edges, dim=1),
        insertion=_merge_insertions(insertions),
        **{
            f.name: torch.cat([getattr(s.trace, f.name) for s in steps])
            for f in fields(IntegrationStepTrace)
            if f.name not in ("edge_index", "insertion")
        },
    )
    return StepData(
        mol,
        torch.cat([s.t for s in steps]),
        0.0,
        any(s.is_final for s in steps),
        trace,
    )


@dataclass
class ReplayBatch:
    """Only immutable trajectory data are reused between optimizer passes."""

    state: StepData
    triu: torch.Tensor
    dt: torch.Tensor
    terminal: torch.Tensor
    edited_pairs: torch.Tensor
    edited_atoms: torch.Tensor
    terminal_atoms: torch.Tensor | None = None
    _integrator: RateIntegrator | None = field(init=False, default=None, repr=False)
    _masses: ScheduleStepMasses | None = field(init=False, default=None, repr=False)

    @classmethod
    def pack(cls, steps):
        """Offset node and insertion indices independently and validate pair order."""
        state = _combine_steps(steps)
        mol, trace = state.mol_t, state.trace
        triu, inverse = batched_triu_edge_layout(
            mol.edge_index, mol.batch, mol.num_nodes_per_graph
        )
        if not torch.equal(mol.edge_index[:, triu], trace.edge_index):
            raise RuntimeError("Edge ordering changed between rollout and replay")
        mol._replay_layout = (triu, inverse)
        dt = torch.cat([torch.full_like(s.t, s.dt) for s in steps])
        terminal = torch.cat(
            [torch.full_like(s.t, s.is_final, dtype=torch.bool) for s in steps]
        )
        # These are immutable action indices, shared by the reference and
        # subsequent policy passes. Every surviving pair still pays the gate.
        src, dst = trace.edge_index
        keep = ~trace.node_deletions
        edits = trace.edge_substitutions & keep[src] & keep[dst]
        return cls(
            state,
            triu,
            dt,
            terminal,
            edits.nonzero().flatten(),
            trace.node_substitutions.nonzero().flatten(),
            (keep & terminal[mol.batch]).nonzero().flatten()
            if state.is_final
            else None,
        )

    def _step_masses(self, integrator, steps):
        """Only fixed, built-in schedules are constant over a TFPO update."""
        if self._masses is not None and self._integrator is integrator:
            return self._masses
        # Evaluate each schedule on its original grid, including the endpoint override.
        grid = [
            integrator.schedule_step_masses(s.t, s.dt, is_final=s.is_final)
            for s in steps
        ]
        masses = ScheduleStepMasses(
            *(
                torch.cat([getattr(g, f.name) for g in grid])
                for f in fields(ScheduleStepMasses)
            )
        )
        if (
            type(integrator) is RateIntegrator
            and "schedule_step_masses" not in vars(integrator)
            and all(
                type(schedule)
                in (
                    LinearSchedule,
                    CubicSchedule,
                    FastPowerSchedule,
                    SmoothstepSchedule,
                    BetaSchedule,
                )
                for schedule in (
                    integrator.sub_schedule,
                    integrator.sub_e_schedule,
                    integrator.ins_schedule,
                    integrator.del_schedule,
                )
            )
            and not any(getattr(masses, f.name).requires_grad for f in fields(masses))
        ):
            self._integrator, self._masses = integrator, masses
        return masses

    def score(self, module, steps, cfg):
        """Run one policy call and return per-step vectors in trajectory order."""
        masses = self._step_masses(module.integrator, steps)
        model = module._get_model()
        readouts = {}
        if (
            type(model) in (DiTBackboneWithHeads, PocketConditionalDiTBackboneWithHeads)
            and type(model.heads) is MultiHeadModule
            and model.heads.independent_adapters
            and type(model.insertion_head) in (UnimodalInsertionHead, GMMInsertionHead)
        ):
            readouts["class_edges"] = self.triu[self.edited_pairs]
            ins = self.state.trace.insertion
            readouts["insertion_rows"] = ins.spawn_node_idx if ins else self.triu[:0]
        predictions = replay_forward(model, self.state.mol_t, self.state.t, **readouts)
        scores = action_log_probs(
            module, predictions, self.state, cfg, packed=self, masses=masses
        )
        parts = {k: v.reshape(len(steps), -1).unbind() for k, v in scores.items()}
        return [{k: vals[i] for k, vals in parts.items()} for i in range(len(steps))]
