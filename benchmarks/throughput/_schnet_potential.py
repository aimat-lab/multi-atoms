"""Plain atomic-number SchNet potential for the multiatoms benchmark engines.

A minimal, prior-free SchNet (element embeddings -> energy -> autograd forces)
plugged into ``MultiAtoms`` via a small :class:`ModelManager`, matched to the
mlcg side (see ``config.py``).
"""

from __future__ import annotations

from typing import List

import config  # the entry script puts this directory on sys.path
import numpy as np
import torch
from torch import Tensor
from torch_geometric.nn.models import SchNet

from multiatoms import ModelManager


class PlainSchNet(torch.nn.Module):
    """Vanilla PyG SchNet wrapper exposing a ``get_forces`` helper."""

    def __init__(self) -> None:
        super().__init__()
        self.net = SchNet(
            hidden_channels=config.HIDDEN_CHANNELS,
            num_filters=config.NUM_FILTERS,
            num_interactions=config.NUM_INTERACTIONS,
            num_gaussians=config.NUM_GAUSSIANS,
            cutoff=config.CUTOFF,
            max_num_neighbors=config.MAX_NUM_NEIGHBORS,
        )

    def forward(self, z: Tensor, pos: Tensor, batch: Tensor) -> Tensor:
        return self.net(z.long(), pos, batch)

    def get_forces(self, energy: Tensor, pos: Tensor) -> Tensor:
        grad = torch.autograd.grad(energy.sum(), pos, create_graph=False)[0]
        return -grad


class SchNetBatchProcessor(ModelManager):
    """Batches identical-topology replicas into one SchNet forward pass.

    All replicas share the same atom ordering (copies of one PDB), so the atomic
    numbers ``z`` are a fixed per-system template tiled across the batch.
    Positions stay in Angstrom, the same unit convention as the mlcg side, so
    the radius graph (cutoff in Angstrom) is identical between engines.
    """

    def __init__(self, model: torch.nn.Module, device: str, z_template: np.ndarray):
        super().__init__(model, device)
        self._z = torch.tensor(z_template, dtype=torch.long, device=device)

    def curate_batch(self, atoms_list: List) -> dict[str, Tensor]:
        n_systems = len(atoms_list)
        n_atoms = len(atoms_list[0])
        positions = np.stack([a.positions for a in atoms_list]).reshape(-1, 3)
        pos = torch.tensor(positions, dtype=torch.float32, device=self.device)
        z = self._z.repeat(n_systems)
        batch = torch.arange(n_systems, device=self.device).repeat_interleave(n_atoms)
        return {"z": z, "pos": pos, "batch": batch}

    def model_forward(self, batched_input: dict[str, Tensor]):
        pos = batched_input["pos"]
        pos.requires_grad_(True)
        with torch.set_grad_enabled(True):
            energy = self.model(batched_input["z"], pos, batched_input["batch"])
            forces = self.model.get_forces(energy, pos)
        return energy, forces
