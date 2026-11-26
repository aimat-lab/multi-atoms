<p align="center">
  <img src="docs/logo.png" alt="multiatoms" width="420">
</p>

<p align="center">
  <a href="https://github.com/aimat-lab/multi-atoms/actions/workflows/ci.yml">
    <img src="https://github.com/aimat-lab/multi-atoms/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT">
  </a>
</p>

Parallel, GPU-batched molecular dynamics (MD) on top of [ASE](https://wiki.fysik.dtu.dk/ase/).

Simulating an ML potential with ASE is very easy. You plug it in as the
calculator and are ready to go. But it is extremely slow since your GPU sits
idle for smaller systems. MultiAtoms bridges this gap: it gives access to the
tools of the ASE library while also being fast.

The figure below shows the speedup achieved by MultiAtoms. Throughput is
measured on one A100 with a SchNet model on a 23-atom Ala-Ala dipeptide, no
solvent. Plain ASE manages 5.8 ns/day. Running more plain ASE simulations side
by side tops out at 17 ns/day (3×), because they share the GPU without batching.
`MultiAtoms` takes that to 240 ns/day (42×), and `PolyAtoms` with 2 workers
reaches 468 ns/day (81×). The comparison is made to
[mlcg](https://github.com/ClementiGroup/mlcg), which reimplements integrators
such as Langevin in torch to be GPU-native. `PolyAtoms` reaches about three
quarters of its 616 ns/day while every simulation stays a standard ASE object
driven by a standard ASE integrator.

![MD throughput scaling on an A100](docs/throughput_scaling.png)

> [!TIP]
> The near-linear rise at the left of the log-log plot is the GPU running
> under-occupied: while capacity is spare, each added simulation buys close to
> its full throughput. The curve flattens where the GPU saturates.

> [!NOTE]
> Measured on a JUWELS Booster node with one A100-SXM4-40GB and 12 cores of an
> AMD EPYC 7402 per run. Each point is the mean of 4 repeats that ran side by
> side on the same node, one GPU each, and the values above are the highest
> points of these curves. Plain ASE stays at 17 ns/day even with all 48 cores
> and 48 processes.

## How does that work?

ML potentials are fast per atom, but small systems underfill the GPU. This is
why `MultiAtoms` runs many MD simulations at once and batches their model
evaluations into a single forward pass. The simulations themselves are ordinary
ASE `Atoms` objects driven by an ordinary ASE integrator (Langevin, Velocity
Verlet, BFGS). A cooperative greenlet scheduler pauses each one when it needs
forces. Once they have all yielded, it collects the pending systems, runs one
batched forward pass, and hands the results back. Nothing in that loop needs to
be GPU-native. The interception happens at `get_forces()`, so any ASE driver
that calls it is batched unchanged.

`PolyAtoms` extends this across processes. It runs several `MultiAtoms`
instances at once, so while one is blocked on its batched forward, the others
keep integrating on the CPU, which keeps the GPU busy.

> [!WARNING]
> Expect a more modest speedup if your systems are already large enough to
> saturate the GPU on their own, or if much of the per-step cost sits outside
> the model forward, such as graph building in `curate_batch`. See
> [docs/usage.md](docs/usage.md) for what batching does and does not cover.

## Install

With [pixi](https://pixi.sh) (recommended for development):

```bash
pixi install
pixi run test
```

Or as a dependency of another project (editable path dep):

```toml
# pixi.toml
[pypi-dependencies]
multiatoms = { path = "../multi-atoms", editable = true }
```

Or straight from git:

```bash
pip install "multiatoms @ git+https://github.com/aimat-lab/multi-atoms.git"
```

Runtime dependencies: `ase`, `numpy`, `greenlet`, `torch`.

## Concepts

| Class          | Role                                                                              |
| -------------- | -------------------------------------------------------------------------------- |
| `MultiAtoms`   | Owns `n_systems` `BatchedAtoms` and exposes `map` / `foreach` / `parallel()`.     |
| `BatchedAtoms` | An ASE `Atoms` subclass whose `get_forces()` yields to the scheduler in parallel. |
| `ModelManager` | Abstract base you subclass to turn a batch of systems into model inputs/outputs.  |
| `HubScheduler` | Trampoline (star-topology) greenlet scheduler; O(1) stack depth regardless of N.  |
| `PolyAtoms`    | Runs `workers` `MultiAtoms` in separate processes sharing one GPU force server.   |

## Quickstart

You implement one method, `curate_batch`, to describe how a list of systems
becomes a batched model input. Everything else (caching, scheduling, result
distribution) is handled for you. Full walkthrough in
[docs/usage.md](docs/usage.md).

```python
multi = MultiAtoms(template="system.pdb", model_manager=manager, n_systems=64)
integrators = multi.map(lambda a: Langevin(a, ...), multi.atoms)

# inside parallel(), get_forces() across all systems is one batched GPU pass
with multi.parallel():
    multi.foreach(lambda i: i.run(1000), integrators)
```

## Contributing

Issues and pull requests are welcome, including questions and "this part was
confusing" reports, not just code. If you wire up a `ModelManager` for a real
MLIP, hearing what worked and what the speedup looked like on your hardware is
especially useful.

Before opening a PR:

```bash
pixi run test           # pytest
pixi run lint           # ruff check
pixi run format         # ruff format (writes)
pixi run format-check   # ruff format --check (what CI gates on)
```

CI runs the same checks on every pull request.

## License

MIT, see [LICENSE](LICENSE).
