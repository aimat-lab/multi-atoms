"""Shared configuration and helpers for the MD throughput scaling benchmark.

Single source of truth for every driver in this directory (``run_ase.py``,
``run_ase_multi.py``, ``run_ours.py``, ``run_mlcg.py``) and the plot.
Deliberately **stdlib-only** so it imports in both benchmark environments (the
repo's ``bench`` env: torch 2.5 / cu118, and the standalone ``mlcg/pixi.toml``:
torch 2.6 / cu124) without pulling in anything env-specific.

The benchmark measures simulated nanoseconds per day as a function of the number
of replicas run in parallel. Every engine runs a *plain atomic-number SchNet*
with matched hyperparameters and random weights: only throughput is measured, so
physics fidelity is irrelevant and identical weights are unnecessary.
"""

from __future__ import annotations

import csv
import platform
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# System: copies of one 23-atom dipeptide (two alanine residues, all-atom).
# --------------------------------------------------------------------------- #
PDB_PATH = HERE / "data" / "AA.pdb"

# --------------------------------------------------------------------------- #
# SchNet hyperparameters (matched across engines as closely as the two
# implementations allow).
# --------------------------------------------------------------------------- #
HIDDEN_CHANNELS = 128
NUM_FILTERS = 128
NUM_INTERACTIONS = 6
NUM_GAUSSIANS = 50  # PyG: num_gaussians; mlcg: num_rbf
CUTOFF = 10.0  # Angstrom. Positions are kept in Angstrom on every side.
MAX_NUM_NEIGHBORS = 64

# --------------------------------------------------------------------------- #
# MD parameters (identical for every engine)
# --------------------------------------------------------------------------- #
TIMESTEP_FS = 0.5  # femtoseconds per step
FRICTION_PER_FS = 0.01  # Langevin friction (1/fs); mlcg friction is converted
TEMPERATURE_K = 300.0
N_STEPS = 2000  # timed production steps per measurement
WARMUP_STEPS = 200  # untimed; absorbs CUDA autotuning / lazy allocations

# --------------------------------------------------------------------------- #
# Sweep: number of parallel replicas to measure (powers of two).
# --------------------------------------------------------------------------- #
SWEEP = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]

# --------------------------------------------------------------------------- #
# Output. ``data/reference/`` holds the published reference measurements, one
# subdirectory per repeat (never written by the drivers); new runs append to
# ``results/``.
# --------------------------------------------------------------------------- #
REFERENCE_DIR = HERE / "data" / "reference"
RESULTS_DIR = HERE / "results"
CSV_PATH = RESULTS_DIR / "scaling.csv"
ASE_CSV_PATH = RESULTS_DIR / "ase_baseline.csv"

CSV_FIELDS = [
    "engine",
    "n_parallel",
    "n_atoms",
    "n_steps",
    "timestep_fs",
    "warmup_steps",
    "wall_s",
    "ns_per_day_per_replica",
    "ns_per_day_aggregate",
    "device",
    "gpu_name",
    "torch_version",
    "git_commit",
    "timestamp",
]


def compute_ns_per_day(
    n_parallel: int, n_steps: int, timestep_fs: float, wall_s: float
) -> tuple[float, float]:
    """Return (per_replica, aggregate) simulated ns/day.

    ``per_replica`` is the conventional MD throughput of a single trajectory.
    ``aggregate`` is the total simulated time across all replicas per wall day,
    the quantity that scales ~linearly with ``n_parallel`` until the GPU
    saturates, then plateaus.
    """
    ns_per_step = timestep_fs * 1e-6  # 1 fs = 1e-6 ns
    sim_ns_per_replica = n_steps * ns_per_step
    per_replica = sim_ns_per_replica / wall_s * 86_400.0
    return per_replica, per_replica * n_parallel


def git_commit() -> str:
    """Short git SHA of the checkout this benchmark runs from, or ``unknown``."""
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def append_row(row: dict, csv_path: Path = CSV_PATH) -> None:
    """Append one measurement row to the CSV, writing a header if new."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def host_label() -> str:
    """Short host description for provenance in logs."""
    return f"{platform.node()} / {platform.platform()}"
