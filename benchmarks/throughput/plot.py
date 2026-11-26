"""Plot the throughput sweep and print peak throughput per engine.

Log-log aggregate ns/day vs parallel simulations for every engine, with a star
marking plain single-trajectory ASE. Reads every CSV below a directory (one
subdirectory per repeat is fine); repeated runs of a point are averaged. With
``--compare-reference`` the peak table also shows each engine's ratio to the
published reference measurements in ``data/reference/``.

    # redraw the README figure from the published reference data
    pixi run -e bench python benchmarks/throughput/plot.py --reference

    # plot a fresh run and compare its peaks to the reference
    pixi run -e bench python benchmarks/throughput/plot.py --compare-reference
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.offsetbox import (  # noqa: E402
    AnchoredOffsetbox,
    TextArea,
    VPacker,
)

try:
    import scienceplots  # noqa: F401,E402

    plt.style.use(["science", "no-latex"])
except Exception:
    pass

MAX_N = 2048
DEFAULT_OUT = config.HERE.parents[1] / "docs" / "throughput_scaling.png"

# k=1..4 shades from one sequential ramp so worker count reads as intensity.
_ORANGES = plt.get_cmap("YlOrRd")
_POOL = {k: _ORANGES(0.35 + 0.6 * (k - 1) / 3) for k in (1, 2, 3, 4)}

# engine id -> (legend label, color). Order here = legend/draw order.
SERIES = {
    "ase_multi": ("plain ASE, parallel simulations", "#4d4d4d"),
    "mlcg": ("mlcg (fully GPU-native, no ASE)", "#9a9a9a"),
    "ours": ("MultiAtoms (single process)", "#1f77b4"),
    "ours_pool_k1": ("PolyAtoms (1 worker)", _POOL[1]),
    "ours_pool_k2": ("PolyAtoms (2 workers)", _POOL[2]),
    "ours_pool_k3": ("PolyAtoms (3 workers)", _POOL[3]),
    "ours_pool_k4": ("PolyAtoms (4 workers)", _POOL[4]),
}
# non-solid = not ours: dashed = separate processes, dotted = GPU-native reference
LINESTYLE = {"ase_multi": "--", "mlcg": ":"}


def find_csvs(root: Path) -> tuple[list[Path], list[Path]]:
    """(scaling + ase_multi CSVs, ase_baseline CSVs) anywhere below ``root``."""
    sweeps = sorted(root.rglob("scaling.csv")) + sorted(root.rglob("ase_multi.csv"))
    return sweeps, sorted(root.rglob("ase_baseline.csv"))


def _rows(csv_paths: list[Path]):
    rows = []
    for csv_path in csv_paths:
        with open(csv_path) as f:
            rows += list(csv.DictReader(f))
    return rows


def load_series(csv_path: list[Path]):
    """Mean aggregate ns/day per (engine, n_parallel)."""
    groups: dict[tuple, list] = defaultdict(list)
    for row in _rows(csv_path):
        n = int(row["n_parallel"])
        if row["engine"] in SERIES and n <= MAX_N:
            groups[(row["engine"], n)].append(float(row["ns_per_day_aggregate"]))
    series: dict[str, dict[str, list]] = defaultdict(lambda: {"n": [], "agg": []})
    for (engine, n), vals in sorted(groups.items()):
        series[engine]["n"].append(n)
        series[engine]["agg"].append(statistics.mean(vals))
    return dict(series)


def load_ase(csv_path: list[Path]) -> float | None:
    """Mean single-replica ns/day from ASE baseline CSVs (None if absent)."""
    vals = [float(r["ns_per_day_per_replica"]) for r in _rows(csv_path)]
    return statistics.mean(vals) if vals else None


def peaks(series) -> dict[str, tuple[float, int]]:
    return {
        e: max(zip(s["agg"], s["n"]), key=lambda t: t[0])
        for e, s in series.items()
        if s["n"]
    }


def gpu_names(csv_paths: list[Path]) -> set[str]:
    return {r["gpu_name"] for r in _rows(csv_paths)}


def plot(series, ase_tput, out: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    if ase_tput is not None:
        # single plain-ASE trajectory: one point at n=1, drawn on top
        ax.plot(
            [1],
            [ase_tput],
            ls="none",
            marker="*",
            ms=16,
            mfc="black",
            mec="white",
            mew=1.0,
            zorder=5,
            label=f"plain ASE, 1 simulation ({ase_tput:.2g} ns/day)",
        )

    for engine, (label, col) in SERIES.items():
        s = series.get(engine)
        if s and s["n"]:
            ax.plot(
                s["n"],
                s["agg"],
                marker="o",
                ms=4.5,
                lw=2.0,
                ls=LINESTYLE.get(engine, "-"),
                color=col,
                label=label,
            )

    ax.set_xscale("log", base=2)
    if ase_tput is not None:
        ax.set_ylim(bottom=ase_tput / 1.2)
    ax.set_yscale("log")
    ax.set_xlabel("parallel simulations")
    ax.set_ylabel("aggregate throughput (ns/day)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 0.14),
        fontsize=8.5,
        framealpha=0.9,
        handlelength=3.5,  # long enough to show dashed / dotted styles
    )

    pk = peaks(series)
    header = "Peak throughput"
    if ase_tput:
        header += " (vs plain ASE, 1 simulation)"
    lines = []
    for engine in SERIES:
        if engine in pk:
            agg = pk[engine][0]
            tail = f"  ({agg / ase_tput:.0f}×)" if ase_tput else ""
            lines.append(f"{SERIES[engine][0]}: {agg:.0f} ns/day{tail}")
    # bold header over the plain lines, in one rounded box
    text = {"fontsize": 8.5, "linespacing": 1.4}
    box = AnchoredOffsetbox(
        loc="upper left",
        child=VPacker(
            children=[
                TextArea(header, textprops={**text, "fontweight": "bold"}),
                TextArea("\n".join(lines), textprops=text),
            ],
            align="left",
            pad=0,
            sep=4,
        ),
        bbox_to_anchor=(0.02, 0.98),
        bbox_transform=ax.transAxes,
        borderpad=0,
        pad=0.5,
        frameon=True,
    )
    box.patch.set_boxstyle("round,pad=0.2")
    box.patch.set(facecolor="white", alpha=0.9, edgecolor="0.7")
    ax.add_artist(box)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--reference",
        action="store_true",
        help="plot the published reference data in data/reference/ instead of results/",
    )
    p.add_argument(
        "--compare-reference",
        action="store_true",
        help="also print each peak's ratio to the reference",
    )
    p.add_argument(
        "--results",
        type=Path,
        default=None,
        help="read every CSV below this directory (e.g. one subdirectory per "
        "repeat) instead of results/",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"PNG path (default: {DEFAULT_OUT} for --reference, "
        "results/throughput_scaling.png otherwise)",
    )
    args = p.parse_args()

    if args.reference:
        root = config.REFERENCE_DIR
        out = args.out or DEFAULT_OUT
    else:
        root = args.results or config.RESULTS_DIR
        out = args.out or root / "throughput_scaling.png"
    csv_path, ase_path = find_csvs(root)

    series = load_series(csv_path)
    ase_tput = load_ase(ase_path)
    if not series and ase_tput is None:
        raise SystemExit(f"no benchmark CSVs below {root}")

    ref_pk, ref_ase_tput = {}, None
    if args.compare_reference:
        ref_csv, ref_ase = find_csvs(config.REFERENCE_DIR)
        ref_pk = peaks(load_series(ref_csv))
        ref_ase_tput = load_ase(ref_ase)

    print(f"CSV files: {len(csv_path)} scaling/ase_multi, {len(ase_path)} ase_baseline")
    print(f"GPU(s): {', '.join(sorted(gpu_names(csv_path + ase_path))) or '?'}")
    print(
        f"{'engine':>14}  {'peak ns/day':>11}  {'@ n':>5}  {'x ASE':>6}"
        + (
            "  {:>9}  {:>6}".format("reference", "ratio")
            if args.compare_reference
            else ""
        )
    )
    table = [("ase", (ase_tput, 1))] if ase_tput is not None else []
    table += [(e, v) for e, v in peaks(series).items()]
    for engine, (agg, n) in table:
        x_ase = f"{agg / ase_tput:6.1f}" if ase_tput else f"{'':>6}"
        line = f"{engine:>14}  {agg:11.1f}  {n:>5}  {x_ase}"
        if args.compare_reference:
            ref = ref_ase_tput if engine == "ase" else ref_pk.get(engine, (None,))[0]
            line += (
                f"  {ref:9.1f}  {agg / ref:6.2f}" if ref else f"  {'-':>9}  {'-':>6}"
            )
        print(line)

    if series:
        gpus = sorted(g.removeprefix("NVIDIA ") for g in gpu_names(csv_path))
        gpu = ", ".join(gpus) or "GPU"
        plot(
            series,
            ase_tput,
            out,
            f"MD throughput: SchNet on Ala-Ala dipeptide, one {gpu}",
        )


if __name__ == "__main__":
    main()
