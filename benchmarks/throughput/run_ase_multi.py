"""Baseline: N independent plain-ASE simulations sharing one GPU.

The "just launch more jobs" reference: N separate processes, each running the
exact single-trajectory setup of ``run_ase.py`` (stock ASE ``Langevin``, one
un-batched forward per step). The processes compete for the GPU; nothing is
batched. All processes warm up, wait at a barrier, then run the timed segment;
throughput counts all N trajectories against the span from the first start to
the last finish. Results go to ``results/ase_multi.csv`` (engine ``ase_multi``).

    pixi run -e bench python benchmarks/throughput/run_ase_multi.py --sweep 1,2,4,8,12
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from _schnet_potential import PlainSchNet, SchNetBatchProcessor  # noqa: E402
from ase import units  # noqa: E402
from ase.md.langevin import Langevin  # noqa: E402
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution  # noqa: E402
from run_ase import SchNetASECalculator, log  # noqa: E402


def _one_trajectory(
    worker_id: int, *, device: str, n_steps: int, warmup_steps: int, barrier
) -> tuple[float, float]:
    """One plain-ASE trajectory, as in run_ase.py; returns (start, end)."""
    import ase.io

    atoms = ase.io.read(config.PDB_PATH)
    model = PlainSchNet().to(device).eval()
    processor = SchNetBatchProcessor(
        model, device, np.asarray(atoms.get_atomic_numbers())
    )
    atoms.calc = SchNetASECalculator(processor)
    MaxwellBoltzmannDistribution(atoms, temperature_K=config.TEMPERATURE_K)
    dyn = Langevin(
        atoms,
        timestep=config.TIMESTEP_FS * units.fs,
        temperature_K=config.TEMPERATURE_K,
        friction=config.FRICTION_PER_FS / units.fs,
        logfile=None,
    )

    dyn.run(warmup_steps)
    barrier.wait()
    start = time.monotonic()
    dyn.run(n_steps)  # each step syncs: forces are copied back to the CPU
    return start, time.monotonic()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--sweep", default="1,2,4,8,12", help="process counts")
    p.add_argument("--n-steps", type=int, default=config.N_STEPS)
    p.add_argument("--warmup-steps", type=int, default=config.WARMUP_STEPS)
    p.add_argument("--out", type=Path, default=config.RESULTS_DIR / "ase_multi.csv")
    args = p.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    sweep = [int(x) for x in args.sweep.split(",")]
    import ase.io

    n_atoms = len(ase.io.read(config.PDB_PATH))
    log(f"ase_multi | device={device} gpu={gpu_name} | sweep={sweep}")

    ctx = mp.get_context("spawn")
    with ctx.Manager() as manager:
        for n in sweep:
            run = partial(
                _one_trajectory,
                device=device,
                n_steps=args.n_steps,
                warmup_steps=args.warmup_steps,
                barrier=manager.Barrier(n),
            )
            with ctx.Pool(n) as pool:
                spans = pool.map(run, range(n))
            starts, ends = zip(*spans)
            wall_s = max(ends) - min(starts)
            per_replica, aggregate = config.compute_ns_per_day(
                n, args.n_steps, config.TIMESTEP_FS, wall_s
            )
            log(
                f"n_parallel={n:>4} | wall={wall_s:7.3f}s | "
                f"{per_replica:8.2f} ns/day/replica | {aggregate:9.2f} ns/day "
                f"aggregate | start skew {max(starts) - min(starts):.3f}s"
            )
            config.append_row(
                {
                    "engine": "ase_multi",
                    "n_parallel": n,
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
                    "git_commit": config.git_commit(),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                },
                csv_path=args.out,
            )


if __name__ == "__main__":
    main()
