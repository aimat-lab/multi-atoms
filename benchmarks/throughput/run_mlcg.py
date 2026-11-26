"""Benchmark the mlcg engine (ClementiGroup/mlcg ``LangevinSimulation``).

Counterpart of ``run_ours.py`` for mlcg: sweeps the number of parallel replicas
(mlcg's ``n_sims``), runs a Langevin segment with a plain SchNet of matched
hyperparameters and no prior, times it, and appends rows with
``engine="mlcg"`` to ``results/scaling.csv`` so ``plot.py`` overlays it.

mlcg needs Python 3.12 and torch 2.6, so this runs in its own pixi project in
``mlcg/``, not in the ``bench`` environment::

    pixi run --manifest-path benchmarks/throughput/mlcg/pixi.toml \
        python benchmarks/throughput/run_mlcg.py

    # quick CPU sanity check
    pixi run --manifest-path benchmarks/throughput/mlcg/pixi.toml \
        python benchmarks/throughput/run_mlcg.py --device cpu \
        --sweep 1,2 --n-steps 20 --warmup-steps 5 --out /tmp/smoke.csv

Fairness: both engines do exactly one force evaluation per step, so wall time
per step is the like-for-like quantity. The timestep only enters the ns/day
conversion, and both sides use the same ``config.TIMESTEP_FS``, so the
comparison does not depend on mlcg's internal time units. The timed segment
includes building the mlcg simulation object (about a second), which slightly
understates mlcg's throughput, never overstates it.

Energy and forces must reach the simulation at the top level of
``data.out[ENERGY_KEY]`` / ``[FORCE_KEY]``, which only ``SumOut`` populates;
hence the ``SumOut`` wrapper in ``build_model``.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import torch  # noqa: E402


def _stub_allegro_stack() -> None:
    """Register dummy ``nequip``/``allegro`` modules so ``import mlcg.nn`` works.

    ``mlcg.nn.__init__`` eagerly imports ``.allegro``, which imports the nequip
    and allegro packages. This benchmark only uses SchNet and never instantiates
    Allegro, and ``allegro.py`` references those symbols only inside method
    bodies, so import-time stubs are enough. Stubbing is skipped if the real
    packages are importable.
    """
    import types

    def _make(modname: str, submods: tuple[str, ...]) -> None:
        try:
            __import__(modname)
            return
        except Exception:
            pass

        def _fake_getattr(attr: str):
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)  # let import/inspect see it as absent
            return type(attr, (), {})

        for full in (modname, *submods):
            mod = types.ModuleType(full)
            mod.__path__ = []  # mark as package so submodule imports resolve
            mod.__getattr__ = _fake_getattr
            sys.modules[full] = mod

    _make(
        "nequip", ("nequip.data", "nequip.nn", "nequip.nn.embedding", "nequip.nn.mlp")
    )
    _make("allegro", ("allegro.nn",))


_stub_allegro_stack()

from mlcg.data._keys import ENERGY_KEY, FORCE_KEY  # noqa: E402
from mlcg.data.atomic_data import AtomicData  # noqa: E402
from mlcg.nn import CosineCutoff, GaussianBasis, GradientsOut, SumOut  # noqa: E402
from mlcg.nn.schnet import StandardSchNet  # noqa: E402
from mlcg.simulation.langevin import LangevinSimulation  # noqa: E402

# Standard atomic masses (amu) by atomic number, enough for H/C/N/O.
_MASSES = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999}


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def build_model() -> torch.nn.Module:
    """Plain SchNet matched to the multiatoms side, wrapped to output forces.

    Uses a Gaussian radial basis to stay close to PyG SchNet's
    GaussianSmearing (mlcg also ships ExpNormalBasis; Gaussian is the nearer
    analogue).
    """
    schnet = StandardSchNet(
        rbf_layer=GaussianBasis(cutoff=config.CUTOFF, num_rbf=config.NUM_GAUSSIANS),
        cutoff=CosineCutoff(cutoff_lower=0.0, cutoff_upper=config.CUTOFF),
        output_hidden_layer_widths=[config.HIDDEN_CHANNELS // 2],
        hidden_channels=config.HIDDEN_CHANNELS,
        num_filters=config.NUM_FILTERS,
        num_interactions=config.NUM_INTERACTIONS,
        max_num_neighbors=config.MAX_NUM_NEIGHBORS,
    )
    # GradientsOut writes energy/forces nested under data.out[model.name]; the
    # simulation reads top-level data.out[ENERGY_KEY]/[FORCE_KEY], which only
    # SumOut populates (summing each sub-model). So wrap even a single model in
    # SumOut, keyed by the name GradientsOut writes to.
    force_net = GradientsOut(schnet, targets=FORCE_KEY)
    return SumOut(
        torch.nn.ModuleDict({force_net.name: force_net}),
        targets=[ENERGY_KEY, FORCE_KEY],
    )


def make_configurations(n_parallel: int) -> list:
    """Build ``n_parallel`` identical AtomicData replicas of the benchmark system."""
    import ase.io

    atoms = ase.io.read(config.PDB_PATH)
    pos = torch.tensor(atoms.get_positions(), dtype=torch.float32)  # Angstrom
    z = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)
    masses = torch.tensor([_MASSES[int(zi)] for zi in z], dtype=torch.float32)

    return [
        AtomicData.from_points(pos=pos.clone(), atom_types=z.clone(), masses=masses)
        for _ in range(n_parallel)
    ]


def measure(n_parallel: int, device: str, n_steps: int, warmup_steps: int) -> float:
    """Run one replica-count point and return the timed production seconds."""
    model = build_model().to(device).eval()
    beta = 1.0  # affects only the thermostat, not throughput

    def run_segment(n_timesteps: int, outdir: str) -> None:
        sim = LangevinSimulation(
            config.FRICTION_PER_FS,
            dt=config.TIMESTEP_FS * 1e-3,  # ps; physical only, not timing-relevant
            n_timesteps=n_timesteps,
            save_interval=n_timesteps,  # save once at the end, minimal IO
            device=device,
            filename=str(Path(outdir) / "bench"),
        )
        sim.attach_model_and_configurations(
            model, make_configurations(n_parallel), beta=beta
        )
        sim.simulate()

    with tempfile.TemporaryDirectory() as tmp:
        # Warmup (untimed).
        run_segment(warmup_steps, tmp)
        if device == "cuda":
            torch.cuda.synchronize()

        # Timed production segment.
        start = time.perf_counter()
        run_segment(n_steps, tmp)
        if device == "cuda":
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - start

    return wall_s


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
    p.add_argument("--out", type=Path, default=config.CSV_PATH, help="CSV to append to")
    args = p.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    sweep = [int(x) for x in args.sweep.split(",")] if args.sweep else config.SWEEP

    import ase.io

    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    n_atoms = len(ase.io.read(config.PDB_PATH))
    commit = config.git_commit()
    log(
        f"mlcg | device={device} gpu={gpu_name} | sweep={sweep} | "
        f"n_steps={args.n_steps} warmup={args.warmup_steps} | "
        f"torch={torch.__version__} | commit={commit} | host={config.host_label()}"
    )

    for n in sweep:
        try:
            wall_s = measure(n, device, args.n_steps, args.warmup_steps)
        except RuntimeError as e:  # most likely CUDA OOM at large n
            log(f"n_parallel={n}: aborted ({e}). Stopping sweep.")
            break
        per_replica, aggregate = config.compute_ns_per_day(
            n, args.n_steps, config.TIMESTEP_FS, wall_s
        )
        log(
            f"n_parallel={n:>4} | wall={wall_s:7.3f}s | "
            f"{per_replica:8.2f} ns/day/replica | {aggregate:9.2f} ns/day aggregate"
        )
        config.append_row(
            {
                "engine": "mlcg",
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
                "git_commit": commit,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            },
            csv_path=args.out,
        )

    log(f"done, rows appended to {args.out}")


if __name__ == "__main__":
    main()
