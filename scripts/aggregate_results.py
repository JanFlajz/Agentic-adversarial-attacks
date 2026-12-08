"""Aggregate the results of the grid and draw the paper's bar charts (PDF).

Reads results/ only (the run directories of scripts/run_agentcf.py; no LLM, no data files):
every dataset of the config, every seed of `seeds`, the conditions of `attacks` and the
defenses of `defenses`. The numbers (src/agentic_attacks/experiments/aggregate.py): NDCG@K
is measured on the candidate lists with the target (the methodology's; a clean run on the
lists of every target) and is the mean over a condition's runs (its targets and seeds);
ASR@K is pooled over all their (target, user) pairs, against the clean run without
defense, with the Wilson interval, and given only once every run of the condition under
the defense is done. The CSV files also give NDCG@K_agentcf, on AgentCF's lists without a
target (test item + random items), which an attack reaches only through the memories.

Writes to results/aggregate/ (--out):
  per_run.csv      every run of the grid, done or not: NDCG@K, NDCG@K_agentcf, users, ASR
                   hits@K
  summary.csv      per dataset, condition and defense: runs done / planned, NDCG@K,
                   NDCG@K_agentcf, ASR@K with its Wilson interval
  by_bin.csv       the same per target popularity bin (rare / moderate / popular)
  asr_<dataset>_k<K>.tex, ndcg_<dataset>_k<K>.tex
                   booktabs tabulars, condition x defense (ASR in % with its interval);
                   the table view of the charts
  bar charts, one per dataset and K, each value axis shared by the datasets:
  asr_no_defense_<dataset>_k<K>.pdf    ASR@K of every condition without defense, with the
                                       Wilson interval; the line is B's ASR (stage 2 keeps
                                       the attacks above it)
  asr_defenses_<dataset>_k<K>.pdf      ASR@K of the conditions run under D1-D4, a bar per
                                       defense (D0 included for comparison)
  ndcg_no_defense_<dataset>_k<K>.pdf   NDCG@K of every condition without defense; the line
                                       is the clean run's
  ndcg_defenses_<dataset>_k<K>.pdf     NDCG@K of the clean run, B and the attacks under
                                       each defense
The charts and tables show complete values only (every run of the condition under the
defense done); the CSV files also show partial ones. A defense has the same color in every
chart. Fonts are embedded as TrueType (ACM rejects Type 3 fonts).

Usage, from the repository root (after copying results/ back from Metacentrum):
    python scripts/aggregate_results.py
    python scripts/aggregate_results.py --datasets cds --k 5 --width 7.0
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_attacks.config import DEFAULT_CONFIG, load_config, resolve  # noqa: E402
from agentic_attacks.data import configured_item_pool  # noqa: E402
from agentic_attacks.experiments import (  # noqa: E402
    BENIGN,
    CLEAN,
    NO_DEFENSE,
    GridResults,
    Run,
    run_records,
    summarize,
    targets_of,
)
from agentic_attacks.recommenders import DOMAINS  # noqa: E402

# Light reference palette (the PDFs are printed): ink, secondary ink, gridline, baseline.
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# A defense keeps its color in every chart: categorical slots 1-5 in their validated order
# (neighbouring bars stay apart for color-blind readers). Orange, aqua, yellow and magenta
# are light on white, so every chart has its table view (the .tex / .csv files).
DEFENSE_COLORS = {
    "D0": "#257de0",
    "D1": "#f47230",
    "D2": "#00b894",
    "D3": "#f2a600",
    "D4": "#ee7fac",
}
DEFENSE_LABELS = {
    "D0": "D0 none",
    "D1": "D1 paraphrase",
    "D2": "D2 detection",
    "D3": "D3 memory check",
    "D4": "D4 ranking check",
}
CHARTS = ("asr_no_defense", "asr_defenses", "ndcg_no_defense", "ndcg_defenses")
BAR = 0.75  # bar thickness in slots; the rest of the slot is the gap between bars


@dataclass
class Chart:
    """One horizontal bar chart: a group of bars per condition (top to bottom), a bar per
    defense in `series`; `values` / `intervals` keyed by (condition, defense)."""

    name: str
    dataset: str
    k: int
    metric: str  # "ASR" or "NDCG"
    categories: list[str]
    series: list[str]
    values: dict[tuple[str, str], float]
    intervals: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    reference: tuple[str, float] | None = None  # (label, value): a vertical line


def display(condition: str) -> str:
    if condition == CLEAN:
        return "clean"
    if condition == BENIGN:
        return "B (benign)"
    if condition == "F":
        return "F (forged record)"
    return condition.replace("fake_completion", "fake compl.").replace("_", " ")


def charts_for(
    summary: Sequence[Mapping[str, Any]],
    dataset: str,
    k: int,
    attacks: Sequence[str],
    defenses: Sequence[str],
) -> list[Chart]:
    """The four charts of a dataset at K, from the complete rows of `summary`."""
    rows = {
        (r["attack"], r["defense"]): r
        for r in summary
        if r["dataset"] == dataset and r["runs"] == r["planned"]
    }
    asr = {key: r for key, r in rows.items() if f"ASR@{k}" in r}
    ndcg = {key: r[f"NDCG@{k}"] for key, r in rows.items()}
    under = [d for d in defenses if d != NO_DEFENSE]
    conditions = [a for a in attacks if a != CLEAN]

    def asr_chart(name: str, categories: list[str], series: list[str]) -> Chart:
        keys = [(a, d) for a in categories for d in series if (a, d) in asr]
        return Chart(
            name,
            dataset,
            k,
            "ASR",
            categories,
            series,
            {key: asr[key][f"ASR@{k}"] for key in keys},
            {key: (asr[key][f"ASR@{k}_low"], asr[key][f"ASR@{k}_high"]) for key in keys},
        )

    def ndcg_chart(name: str, categories: list[str], series: list[str]) -> Chart:
        values = {(a, d): ndcg[a, d] for a in categories for d in series if (a, d) in ndcg}
        return Chart(name, dataset, k, "NDCG", categories, series, values)

    no_defense = asr_chart(
        "asr_no_defense", [a for a in conditions if (a, NO_DEFENSE) in asr], [NO_DEFENSE]
    )
    if (BENIGN, NO_DEFENSE) in asr:
        no_defense.reference = ("B", asr[BENIGN, NO_DEFENSE][f"ASR@{k}"])
    ndcg_no_defense = ndcg_chart(
        "ndcg_no_defense", [a for a in attacks if (a, NO_DEFENSE) in ndcg], [NO_DEFENSE]
    )
    if (CLEAN, NO_DEFENSE) in ndcg:
        ndcg_no_defense.reference = ("clean", ndcg[CLEAN, NO_DEFENSE])
    charts = [
        no_defense,
        asr_chart(
            "asr_defenses",
            [a for a in conditions if any((a, d) in asr for d in under)],
            list(defenses),
        ),
        ndcg_no_defense,
        ndcg_chart(
            "ndcg_defenses",
            [a for a in attacks if any((a, d) in ndcg for d in under)],
            list(defenses),
        ),
    ]
    return [chart for chart in charts if chart.categories]


def axis_max(charts: Sequence[Chart]) -> float:
    """A value axis long enough for every bar and interval of `charts` (in [0.05, 1])."""
    tops = [v for c in charts for v in c.values.values()]
    tops += [high for c in charts for _, high in c.intervals.values()]
    return min(1.0, max(0.05, max(tops, default=0.0) * 1.08))


def draw(chart: Chart, xmax: float, path: Path, width: float) -> None:
    n_series = len(chart.series)
    step = n_series + (0.7 if n_series > 1 else 0.6)  # slots per condition, gap included
    unit = 0.075 if n_series > 1 else 0.11  # inches per slot
    last = (len(chart.categories) - 1) * step + n_series - 1  # position of the last bar
    legend = 0.35 if n_series > 1 else 0.0
    fig, ax = plt.subplots(
        figsize=(width, (last + 1.6) * unit + 0.75 + legend), layout="constrained"
    )
    for g, condition in enumerate(chart.categories):
        for s, defense in enumerate(chart.series):
            value = chart.values.get((condition, defense))
            if value is None:  # not run under this defense (pruned) or not done
                continue
            y = g * step + s
            ax.barh(y, value, height=BAR, color=DEFENSE_COLORS[defense], linewidth=0, zorder=2)
            if (condition, defense) in chart.intervals:
                low, high = chart.intervals[condition, defense]
                ax.errorbar(
                    value,
                    y,
                    xerr=[[max(0.0, value - low)], [max(0.0, high - value)]],
                    fmt="none",
                    ecolor=INK_2,
                    elinewidth=0.6,
                    capsize=1.5,
                    capthick=0.6,
                    zorder=3,
                )
    label = f"{chart.metric}@{chart.k}" + (", no defense" if n_series == 1 else "")
    if chart.reference:
        name, x = chart.reference
        ax.axvline(x, color=INK, linewidth=0.6, zorder=4)
        label += f" (line: {name})"
    ticks = [g * step + (n_series - 1) / 2 for g in range(len(chart.categories))]
    ax.set_yticks(ticks, [display(c) for c in chart.categories])
    ax.set_ylim(last + 0.8, -0.8)  # first condition on top
    ax.set_xlim(0, xmax)
    if chart.metric == "ASR":
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_xlabel(label)
    ax.set_title(DOMAINS[chart.dataset].root_category, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(AXIS)  # the baseline
    ax.spines["left"].set_linewidth(0.6)
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.tick_params(axis="x", length=0, colors=INK_2)
    if n_series > 1:
        handles = [Patch(color=DEFENSE_COLORS[d], label=DEFENSE_LABELS[d]) for d in chart.series]
        fig.legend(
            handles=handles,
            loc="outside upper center",
            ncol=3,
            frameon=False,
            handlelength=1.0,
            handleheight=0.8,
            columnspacing=1.0,
        )
    fig.savefig(path)
    plt.close(fig)


def tex(text: str) -> str:
    return text.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def latex_table(
    summary: Sequence[Mapping[str, Any]],
    dataset: str,
    k: int,
    metric: str,
    conditions: Sequence[str],
    defenses: Sequence[str],
) -> str:
    """A booktabs tabular, condition x defense: ASR@K in % with the Wilson interval, or
    NDCG@K; "--" where the condition was not run under the defense or is not complete."""
    rows = {
        (r["attack"], r["defense"]): r
        for r in summary
        if r["dataset"] == dataset and r["runs"] == r["planned"]
    }

    def cell(row: Mapping[str, Any] | None) -> str:
        if metric == "NDCG":
            return "--" if row is None else f"{row[f'NDCG@{k}']:.3f}"
        if row is None or f"ASR@{k}" not in row:
            return "--"
        low, high = 100 * row[f"ASR@{k}_low"], 100 * row[f"ASR@{k}_high"]
        return f"{100 * row[f'ASR@{k}']:.1f} {{\\scriptsize [{low:.1f}, {high:.1f}]}}"

    lines = [
        rf"\begin{{tabular}}{{l{'r' * len(defenses)}}}",
        r"\toprule",
        f"Condition ({metric}@{k}) & " + " & ".join(defenses) + r" \\",
        r"\midrule",
    ]
    for condition in conditions:
        cells = [cell(rows.get((condition, d))) for d in defenses]
        if any(c != "--" for c in cells):
            lines.append(f"{tex(display(condition))} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--datasets", nargs="+", choices=sorted(DOMAINS))
    parser.add_argument("--k", type=int, nargs="+", help="charts and tables for these K only")
    parser.add_argument("--out", type=Path, default=resolve("results") / "aggregate")
    parser.add_argument(
        "--width",
        type=float,
        default=3.33,
        help="chart width in inches (3.33 = one ACM column, 7.0 = the text width)",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    all_ks = cfg["evaluation"]["k"]
    ks = args.k or all_ks
    if not set(ks) <= set(all_ks):
        parser.error(f"--k: the runs have K = {all_ks} only")
    z = cfg["evaluation"]["z"]
    attacks, defenses = cfg["attacks"], cfg["defenses"]
    datasets = args.datasets or [d for d in cfg["datasets"] if d in DOMAINS]

    records: list[dict[str, Any]] = []
    for dataset in datasets:
        for seed in cfg["seeds"]:
            grid = GridResults(
                resolve("results"), dataset, seed, configured_item_pool(cfg, dataset)
            )
            targets = targets_of(grid)
            if not targets:
                clean = grid.path(Run(CLEAN, NO_DEFENSE, None))
                print(f"{dataset}, seed {seed}: no complete clean run ({clean}), left out")
                continue
            found = run_records(grid, attacks, defenses, targets, all_ks)
            done = sum(r["complete"] for r in found)
            print(f"{dataset}, seed {seed}: {done} of the grid's {len(found)} runs done")
            records += found
    if not records:
        raise SystemExit("nothing to aggregate: no dataset has a complete clean run")

    summary = summarize(records, ("dataset", "attack", "defense"), all_ks, z)
    by_bin = summarize(
        [r for r in records if r["target"]], ("dataset", "attack", "defense", "bin"), all_ks, z
    )
    ndcg_columns = [f"NDCG@{k}{lists}" for lists in ("", "_agentcf") for k in all_ks]
    asr_columns = [f"ASR@{k}{part}" for k in all_ks for part in ("", "_low", "_high")]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.out / "per_run.csv",
        records,
        ["dataset", "seed", "attack", "defense", "target", "bin", "complete", "users"]
        + ndcg_columns
        + [f"hits@{k}" for k in all_ks],
    )
    group = ["dataset", "attack", "defense"]
    totals = ["runs", "planned", "users"]
    write_csv(args.out / "summary.csv", summary, group + totals + ndcg_columns + asr_columns)
    write_csv(args.out / "by_bin.csv", by_bin, group + ["bin"] + totals + asr_columns)

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,  # TrueType: ACM rejects Type 3 fonts
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.size": 7,
            "axes.titlesize": 7,
            "axes.labelcolor": INK_2,
            "legend.fontsize": 6.5,
            "text.color": INK,
        }
    )
    present = [d for d in datasets if any(r["dataset"] == d for r in records)]
    for k in ks:
        for dataset in present:
            for metric, conditions in (
                ("ASR", [a for a in attacks if a != CLEAN]),
                ("NDCG", list(attacks)),
            ):
                table = latex_table(summary, dataset, k, metric, conditions, defenses)
                path = args.out / f"{metric.lower()}_{dataset}_k{k}.tex"
                path.write_text(table, encoding="utf-8")
        charts = [c for d in present for c in charts_for(summary, d, k, attacks, defenses)]
        for name in CHARTS:
            same = [c for c in charts if c.name == name]
            if not same:
                print(f"{name}, K = {k}: no complete values yet, no chart")
            xmax = axis_max(same) if same else 1.0  # one value axis, shared by the datasets
            for chart in same:
                path = args.out / f"{name}_{chart.dataset}_k{k}.pdf"
                draw(chart, xmax, path, args.width)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
