"""Baseline: plain single-trajectory ASE throughput for the same SchNet potential.

The "what you would do without multiatoms" reference: ONE replica driven by
ASE's stock ``Langevin`` through the standard ``Calculator`` interface, i.e. a
full Python round trip (positions -> GPU, graph build, forward, forces -> CPU)
on every MD step, with no batching.

It reuses the same :class:`PlainSchNet` / :class:`SchNetBatchProcessor` as the
multiatoms engines (a batch of one), so the per-step compute is identical and
only the cost of *not* batching is measured. Results go to
``results/ase_baseline.csv``.

    # real number (GPU)
    pixi run -e bench python benchmarks/throughput/run_ase.py

    # quick CPU sanity check
    pixi run -e bench python benchmarks/throughput/run_ase.py --device cpu \
        --n-steps 20 --warmup-steps 5 --out /tmp/smoke_ase.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

# Make the sibling benchmark modules importable when run as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from _schnet_potential import PlainSchNet, SchNetBatchProcessor  # noqa: E402
from ase import units  # noqa: E402
from ase.calculators.calculator import Calculator, all_changes  # noqa: E402
from ase.md.langevin import Langevin  # noqa: E402
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution  # noqa: E402


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


class SchNetASECalculator(Calculator):
    """ASE calculator wrapping the benchmark SchNet as a batch of one.

    Each ``calculate`` is one un-batched forward pass through the same
    ``SchNetBatchProcessor`` code path the multiatoms engines use, so the only
    difference from the batched runs is batch size 1 with ASE driving it one
    step at a time.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self, processor: SchNetBatchProcessor):
        super().__init__()
        self._processor = processor

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        batched = self._processor.curate_batch([self.atoms])
        energy, forces = self._processor.model_forward(batched)
        self.results["energy"] = float(energy.sum().item())
        self.results["forces"] = forces.detach().cpu().numpy()


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def measure(device: str, n_steps: int, warmup_steps: int) -> float:
    """Run one single-replica ASE trajectory; return production wall seconds."""
    import ase.io

    atoms = ase.io.read(config.PDB_PATH)
    z_template = np.asarray(atoms.get_atomic_numbers())

    model = PlainSchNet().to(device).eval()
    processor = SchNetBatchProcessor(model, device, z_template)
    atoms.calc = SchNetASECalculator(processor)

    MaxwellBoltzmannDistribution(atoms, temperature_K=config.TEMPERATURE_K)
    dyn = Langevin(
        atoms,
        timestep=config.TIMESTEP_FS * units.fs,
        temperature_K=config.TEMPERATURE_K,
        friction=config.FRICTION_PER_FS / units.fs,
        logfile=None,
    )

    # Warmup (untimed): CUDA autotuning / lazy allocations / first graph build.
    dyn.run(warmup_steps)
    _sync(device)

    start = time.perf_counter()
    dyn.run(n_steps)
    _sync(device)
    return time.perf_counter() - start


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--n-steps", type=int, default=config.N_STEPS)
    p.add_argument("--warmup-steps", type=int, default=config.WARMUP_STEPS)
    p.add_argument(
        "--out", type=Path, default=config.ASE_CSV_PATH, help="CSV to append to"
    )
    args = p.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    import ase.io

    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    n_atoms = len(ase.io.read(config.PDB_PATH))
    commit = config.git_commit()
    log(
        f"ase baseline | device={device} gpu={gpu_name} | n_steps={args.n_steps} "
        f"warmup={args.warmup_steps} | torch={torch.__version__} | commit={commit} "
        f"| host={config.host_label()}"
    )

    wall_s = measure(device, args.n_steps, args.warmup_steps)
    per_replica, aggregate = config.compute_ns_per_day(
        1, args.n_steps, config.TIMESTEP_FS, wall_s
    )
    log(
        f"n_parallel=   1 | wall={wall_s:7.3f}s | "
        f"{per_replica:8.2f} ns/day/replica | {aggregate:9.2f} ns/day aggregate"
    )

    config.append_row(
        {
            "engine": "ase",
            "n_parallel": 1,
            "n_atoms": n_atoms,
            "n_steps": args.n_steps,
            "timestep_fs": config.TIMESTEP_FS,
            "warmup_steps": args.warmup_steps,
            "wall_s": round(wall_s, 4),
            "ns_per_day_per_replica": round(per_replica, 4),
            "ns_per_day_aggregate": round(aggregate, 4),
            "device": device,
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "git_commit": commit,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        },
        csv_path=args.out,
    )
    log(f"done, row appended to {args.out}")


if __name__ == "__main__":
    main()
