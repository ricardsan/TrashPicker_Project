"""Box plots of the detector's confidence in the objects the rig picked.

Two figures, both from `Good experments/class_conf.csv`, written beside it:

    conf_by_class.png      one box per material class
    conf_by_scenario.png   the same 127 values, one box per scenario

    python experiments/confidence_figures.py
    python experiments/confidence_figures.py --only conf_by_class     # rebuild one figure
    python experiments/confidence_figures.py --out-dir plots_for_text

Unlike the two sibling scripts, which each map a CSV to a PNG of the same name, both figures here
read the *same* CSV and differ only in which column they group by -- so a Figure names its CSV and
its PNG separately. The CSV holds one row per pick, not a summary, so matplotlib computes the
quartiles, whiskers and outliers itself and nothing is precomputed in between. `take` and `cycle`
are ignored by never being named as columns to read.

Both figures are pinned to the same y range so a box in one is read at the same scale as a box in
the other. (0.70, 1.00) is the tightest round range containing every value -- the lowest is 0.724
-- and it keeps the boxes at a readable 11-18% of the axis, where a 0-1 axis would squash them to
3-5%. See ylim in the EDIT HERE block, and `experiments/README.md` for how to read a box plot.

Titles, axis labels, axis ranges, the order of the boxes and the name drawn under each one all
live in the EDIT HERE block below; the plotting code reads them and never invents any of them.

Figure style follows observation_figures.py: Agg backend, no top/right spines, dpi 200.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CSV_DIR = HERE / "Good experments"

# ===========================================================================================
# EDIT HERE. Everything the figures say and span is in this block -- nothing below it needs
# touching to retitle, relabel, reorder or rescale a figure.
# ===========================================================================================

# The column holding the number being plotted. The CSV's other columns -- take, cycle, and
# whichever of class/scenario a figure is not grouping by -- are ignored by never being named.
VALUE_COLUMN = "conf"


@dataclass
class FigureStyle:
    """How one figure looks. `ylim` is the confidence axis, the one worth fixing by hand.

    ylim/xlim are the *axis lengths*: the range the axis spans. Give a pair to pin it, e.g.
    ylim=(0.70, 1.00) so both figures can be compared against the same scale, or leave it None to
    fit whatever is in the CSV. A pinned range the data falls outside of is reported on stderr
    rather than silently cutting boxes or dropping outliers off the bottom.
    """
    title: str
    xlabel: str
    ylabel: str
    ylim: tuple[float, float] | None = (0.70, 1.00)  # confidence axis; None fits the data
    xlim: tuple[float, float] | None = None          # category axis; None fits the boxes
    figsize: tuple[float, float] = (7.0, 4.2)        # inches, the drawn size of the canvas
    tick_rotation: float = 0.0                       # degrees, for long category names
    box_width: float = 0.55
    box_colour: str = "#AEC7E8"                      # the filled middle-half of the data
    edge_colour: str = "#1F4E79"                     # box outline, whiskers and their caps
    median_colour: str = "#C03028"                   # the line across the box
    median_width: float = 2.0
    whis: float = 1.5                                # whisker reach, in box heights beyond it
    show_fliers: bool = True                         # the dots for individual outlying picks
    flier_colour: str = "#C03028"
    flier_marker: str = "o"
    flier_size: float = 4.0
    show_means: bool = True                          # a marker for the mean, next to the median
    mean_colour: str = "#333333"
    mean_marker: str = "D"
    mean_size: float = 4.0
    n_labels: bool = True                            # how many picks each box is built from
    n_label_fmt: str = "n={}"


# Both figures keep the same ylim; see the module docstring for why this range.
CLASS_STYLE = FigureStyle(
    title="Detekcijas ticamība pa materiālu klasēm",
    xlabel="",
    ylabel="Ticamība",
    ylim=(0.70, 1.00),
    figsize=(7.0, 4.2),
)

SCENARIO_STYLE = FigureStyle(
    title="Detekcijas ticamība pa scenārijiem",
    xlabel="",
    ylabel="Ticamība",
    ylim=(0.70, 1.00),
    figsize=(8.0, 4.2),
)

# Left-to-right order of the boxes. An empty tuple falls back to the order the groups first appear
# in the CSV; naming them here lets a figure be reordered without touching the data. A name with
# no rows behind it is reported rather than silently dropped.
CLASS_ORDER = ("glass", "metal", "paper", "plastic")
SCENARIO_ORDER = ("1", "2", "3", "4", "5", "6")

# What to draw under a box instead of the raw CSV text. Anything not listed here is drawn exactly
# as the CSV spells it, so this is a table of overrides, not a restatement of the data -- deleting
# a line falls back to the CSV text.
LABELS: dict[str, str] = {
    # the class column
    "glass": "Stikls",
    "metal": "Metāls",
    "paper": "Papīrs",
    "plastic": "Plastmasa",
    # the scenario column, which holds bare integers
    "1": "1. scenārijs",
    "2": "2. scenārijs",
    "3": "3. scenārijs",
    "4": "4. scenārijs",
    "5": "5. scenārijs",
    "6": "6. scenārijs",
}

# ===========================================================================================
# End of the EDIT HERE block.
# ===========================================================================================


@dataclass
class Figure:
    """One grouping of one CSV -> one PNG."""
    name: str                      # the PNG's stem
    style: FigureStyle
    csv_name: str                  # both figures read the same file
    group_field: str               # the column whose distinct values become the boxes
    order: tuple[str, ...] = ()    # left-to-right order; empty means first-appearance

    @property
    def png_name(self) -> str:
        return f"{self.name}.png"


FIGURES = [
    Figure("conf_by_class", CLASS_STYLE,
           csv_name="class_conf.csv", group_field="class", order=CLASS_ORDER),
    Figure("conf_by_scenario", SCENARIO_STYLE,
           csv_name="class_conf.csv", group_field="scenario", order=SCENARIO_ORDER),
]


def label_for(text: str) -> str:
    """The text to draw for a CSV value. Unknown values are drawn as they are spelled."""
    return LABELS.get(text, text)


def _number(text: str, path: Path, field_name: str) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        raise SystemExit(f"{path.name}: {field_name} is not a number: {text!r}")


def _require(reader: csv.DictReader, path: Path, wanted: list[str]) -> None:
    missing = [name for name in wanted if name not in (reader.fieldnames or [])]
    if missing:
        raise SystemExit(f"{path.name}: no column(s) {', '.join(missing)} "
                         f"(has {', '.join(reader.fieldnames or [])})")


def read_groups(path: Path, group_field: str, order: tuple[str, ...]) -> dict[str, list[float]]:
    """{group: [value, ...]} with one entry per row of the CSV, boxes in `order`.

    Only `group_field` and VALUE_COLUMN are read, so the CSV's other columns are ignored rather
    than having to be stripped out of it.
    """
    groups: dict[str, list[float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _require(reader, path, [group_field, VALUE_COLUMN])
        for row in reader:
            group = (row.get(group_field) or "").strip()
            raw = (row.get(VALUE_COLUMN) or "").strip()
            if not group or not raw:
                continue
            groups.setdefault(group, []).append(_number(raw, path, VALUE_COLUMN))
    if not groups:
        raise SystemExit(f"{path.name}: no data rows")
    if not order:
        return groups
    missing = [name for name in order if name not in groups]
    if missing:
        print(f"  warning: {path.name} has no {group_field} {', '.join(missing)} "
              f"-- dropped from the figure, check the order list")
    # Anything the order forgot still gets drawn, after the names it does list, so adding a
    # scenario to the data cannot make it silently vanish from the figure.
    extra = [name for name in groups if name not in order]
    if extra:
        print(f"  note: {group_field} {', '.join(extra)} not in the order list, drawn last")
    return {name: groups[name] for name in [*order, *extra] if name in groups}


def _fmt(value: float) -> str:
    return f"{value:.0f}" if value == int(value) else f"{value:g}"


def _finish(ax, style: FigureStyle, values: list[float], path: Path) -> None:
    """Ranges, labels and spines.

    The check on a pinned ylim is two-sided, unlike the bar scripts': confidence has a meaningful
    low tail, and a floor set above it would drop outliers off the bottom of the figure without
    leaving any trace that they existed.
    """
    if style.ylim is not None:
        ax.set_ylim(*style.ylim)
        low, high = min(values), max(values)
        if high > style.ylim[1]:
            print(f"  warning: {path.name} ylim tops out at {_fmt(style.ylim[1])} but the data "
                  f"reaches {_fmt(high)} -- raise the top of ylim")
        if low < style.ylim[0]:
            print(f"  warning: {path.name} ylim starts at {_fmt(style.ylim[0])} but the data "
                  f"reaches down to {_fmt(low)} -- lower the bottom of ylim")
    if style.xlim is not None:
        ax.set_xlim(*style.xlim)
    ax.set_title(style.title)
    if style.xlabel:
        ax.set_xlabel(style.xlabel)
    ax.set_ylabel(style.ylabel)
    ax.spines[["top", "right"]].set_visible(False)


def plot_boxes(groups: dict[str, list[float]], style: FigureStyle, path: Path, dpi: int) -> None:
    """One box per group, drawn from the raw values -- matplotlib does the statistics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=style.figsize)
    ax.boxplot(
        list(groups.values()),
        tick_labels=[label_for(name) for name in groups],
        widths=style.box_width,
        whis=style.whis,
        patch_artist=True,
        showfliers=style.show_fliers,
        showmeans=style.show_means,
        boxprops={"facecolor": style.box_colour, "edgecolor": style.edge_colour},
        whiskerprops={"color": style.edge_colour},
        capprops={"color": style.edge_colour},
        medianprops={"color": style.median_colour, "linewidth": style.median_width},
        flierprops={"marker": style.flier_marker, "markersize": style.flier_size,
                    "markerfacecolor": "none", "markeredgecolor": style.flier_colour},
        meanprops={"marker": style.mean_marker, "markersize": style.mean_size,
                   "markerfacecolor": style.mean_colour, "markeredgecolor": "none"},
    )
    if style.tick_rotation:
        plt.setp(ax.get_xticklabels(), rotation=style.tick_rotation, ha="right")
    if style.n_labels:
        # x in data coordinates, y pinned to the bottom of the axes, so the count sits just inside
        # the frame whatever ylim is set to.
        for index, values in enumerate(groups.values(), start=1):
            ax.annotate(style.n_label_fmt.format(len(values)),
                        xy=(index, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color="#555555")
    _finish(ax, style, [v for values in groups.values() for v in values], path)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def build(fig: Figure, csv_dir: Path, out_dir: Path, dpi: int) -> Path:
    groups = read_groups(csv_dir / fig.csv_name, fig.group_field, fig.order)
    png = out_dir / fig.png_name
    plot_boxes(groups, fig.style, png, dpi)
    return png


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv-dir", default=DEFAULT_CSV_DIR, metavar="DIR",
                        help="where the CSV is (default: experiments/Good experments)")
    parser.add_argument("--out-dir", default=None, metavar="DIR",
                        help="where the PNGs go (default: alongside the CSV)")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--only", action="append", choices=[fig.name for fig in FIGURES],
                        metavar="NAME", help="build just this figure; repeatable")
    args = parser.parse_args(argv)

    csv_dir = Path(args.csv_dir)
    out_dir = Path(args.out_dir) if args.out_dir else csv_dir
    if not csv_dir.is_dir():
        raise SystemExit(f"no such folder: {csv_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = [fig for fig in FIGURES if not args.only or fig.name in args.only]
    for fig in wanted:
        print(f"wrote {build(fig, csv_dir, out_dir, args.dpi)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
