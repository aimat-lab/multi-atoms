"""Benchmark MultiAtoms (single process) and PolyAtoms (K worker processes).

Sweeps the number of parallel replicas and, for each, runs an NVT Langevin
production segment with a plain SchNet potential, timing the wall clock and
appending simulated ns/day to ``results/scaling.csv``.

    # MultiAtoms, full sweep (GPU)
    pixi run -e bench python benchmarks/throughput/run_ours.py

    # PolyAtoms with 2 workers, selected points
    pixi run -e bench python benchmarks/throughput/run_ours.py \
        --workers 2 --sweep 256,2048

    # quick CPU sanity check
    pixi run -e bench python benchmarks/throughput/run_ours.py --device cpu \
        --sweep 1,2 --n-steps 20 --warmup-steps 5 --out /tmp/smoke.csv
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path

# Make the sibling benchmark modules importable when run as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from _schnet_potential import PlainSchNet, SchNetBatchProcessor  # noqa: E402
from ase import units  # noqa: E402
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution  # noqa: E402

from multiatoms import MultiAtoms, PolyAtoms  # noqa: E402
from multiatoms.ase_md import FdSafeLangevin, NullLogger  # noqa: E402


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _sync(device: str) -> None:
    """Block until all queued GPU work has finished (no-op on CPU)."""
    if device == "cuda":
        torch.cuda.synchronize()


def _make_integrators(multi: MultiAtoms):
    multi.foreach(
        lambda a: MaxwellBoltzmannDistribution(a, temperature_K=config.TEMPERATURE_K),
        multi.atoms,
    )
    return multi.map(
        lambda a: FdSafeLangevin(
            a,
            timestep=config.TIMESTEP_FS * units.fs,
            temperature_K=config.TEMPERATURE_K,
            friction=config.FRICTION_PER_FS / units.fs,
            logfile=NullLogger(),
        ),
        multi.atoms,
    )


def measure(n_parallel: int, device: str, n_steps: int, warmup_steps: int) -> float:
    """Run one replica-count point in a single process; return production seconds."""
    import ase.io

    z_template = np.asarray(ase.io.read(config.PDB_PATH).get_atomic_numbers())
    model = PlainSchNet().to(device).eval()
    processor = SchNetBatchProcessor(model, device, z_template)

    multi = MultiAtoms(
        template=config.PDB_PATH, model_manager=processor, n_systems=n_parallel
    )
    integrators = _make_integrators(multi)

    # Warmup (untimed): absorbs CUDA autotuning, lazy allocations, graph build.
    with multi.parallel():
        multi.foreach(lambda i: i.run(warmup_steps), integrators)
    _sync(device)

    start = time.perf_counter()
    with multi.parallel():
        multi.foreach(lambda i: i.run(n_steps), integrators)
    _sync(device)
    wall_s = time.perf_counter() - start

    multi.clean_up()
    return wall_s


def _worker_sim(
    multi: MultiAtoms,
    worker_id: int,
    *,
    n_steps: int,
    warmup_steps: int,
    barrier,
) -> tuple[float, float]:
    """Per-worker simulation for PolyAtoms (top level so spawn can pickle it).

    Each worker runs its own untimed warmup, waits at ``barrier`` until every
    worker is warm, then runs the timed production segment and returns its
    ``(start, end)`` on the system-wide monotonic clock. Workers are spawned one
    after another, so without the barrier their production segments would be
    staggered and partly run with the GPU to themselves. The server syncs the
    GPU (``.cpu()`` on the results) before every reply, so the timestamps
    already include GPU time and the contention from sharing the device.
    """
    integrators = _make_integrators(multi)

    with multi.parallel():
        multi.foreach(lambda i: i.run(warmup_steps), integrators)

    barrier.wait()
    start = time.monotonic()
    with multi.parallel():
        multi.foreach(lambda i: i.run(n_steps), integrators)
    return start, time.monotonic()


def measure_pool(
    n_systems: int,
    device: str,
    n_steps: int,
    warmup_steps: int,
    workers: int,
    manager,
) -> float:
    """Run one point with PolyAtoms; return the production span in seconds.

    ``workers`` processes each run ``n_systems`` replicas, sharing one GPU
    server in the main process. The span runs from the first worker's
    production start to the last worker's end, so aggregate throughput counts
    every replica against the full time all of them took.
    """
    import ase.io

    z_template = np.asarray(ase.io.read(config.PDB_PATH).get_atomic_numbers())
    model = PlainSchNet().to(device).eval()
    processor = SchNetBatchProcessor(model, device, z_template)

    with PolyAtoms(
        template=config.PDB_PATH,
        model_manager=processor,
        n_systems=n_systems,
        workers=workers,
    ) as poly:
        spans = poly.run(
            partial(
                _worker_sim,
                n_steps=n_steps,
                warmup_steps=warmup_steps,
                barrier=manager.Barrier(workers),
            )
        )
    starts, ends = zip(*spans)
    log(
        f"  worker start skew {max(starts) - min(starts):.3f}s, "
        f"walls {', '.join(f'{e - s:.2f}' for s, e in spans)}s"
    )
    return max(ends) - min(starts)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument(
        "--sweep",
        default=None,
        help="comma-separated replica counts (default: config.SWEEP)",
    )
    p.add_argument("--n-steps", type=int, default=config.N_STEPS)
    p.add_argument("--warmup-steps", type=int, default=config.WARMUP_STEPS)
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="use PolyAtoms with K worker processes (engine 'ours_pool_k<K>'); each "
        "sweep value is split into K x (value // K) replicas. Needs >= K+1 CPU "
        "cores. Default: single-process MultiAtoms (engine 'ours').",
    )
    p.add_argument("--out", type=Path, default=config.CSV_PATH, help="CSV to append to")
    args = p.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    sweep = [int(x) for x in args.sweep.split(",")] if args.sweep else config.SWEEP
    workers = args.workers
    engine = "ours" if workers is None else f"ours_pool_k{workers}"

    import ase.io

    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    n_atoms = len(ase.io.read(config.PDB_PATH))
    commit = config.git_commit()
    log(
        f"{engine} | device={device} gpu={gpu_name} | sweep={sweep} | "
        f"n_steps={args.n_steps} warmup={args.warmup_steps} | "
        f"torch={torch.__version__} | commit={commit} | host={config.host_label()}"
    )

    # Hosts the start barrier shared by the PolyAtoms workers (spawn context,
    # so no CUDA state is forked into the manager process).
    manager = mp.get_context("spawn").Manager() if workers is not None else None

    for n in sweep:
        # 'n' is the total replica count for this point; split across workers.
        if workers is None:
            n_systems, total = n, n
        else:
            if n < workers:
                log(f"n_parallel={n} < workers={workers}; skipping")
                continue
            n_systems = n // workers
            total = n_systems * workers

        try:
            if workers is None:
                wall_s = measure(n_systems, device, args.n_steps, args.warmup_steps)
            else:
                wall_s = measure_pool(
                    n_systems, device, args.n_steps, args.warmup_steps, workers, manager
                )
        except RuntimeError as e:  # most likely CUDA OOM at large n
            log(f"n_parallel={total}: aborted ({e}). Stopping sweep.")
            break
        per_replica, aggregate = config.compute_ns_per_day(
            total, args.n_steps, config.TIMESTEP_FS, wall_s
        )
        log(
            f"n_parallel={total:>4} | wall={wall_s:7.3f}s | "
            f"{per_replica:8.2f} ns/day/replica | {aggregate:9.2f} ns/day aggregate"
        )
        config.append_row(
            {
                "engine": engine,
                "n_parallel": total,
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

    if manager is not None:
        manager.shutdown()
    log(f"done, rows appended to {args.out}")


if __name__ == "__main__":
    main()
