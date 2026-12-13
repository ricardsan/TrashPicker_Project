"""Bar plots of how far the commanded grasp height sat from the measured detection depth.

Two figures, one per CSV in `Good experments/`, each written beside its CSV under the same name:

    z_diff_by_class.csv     -> z_diff_by_class.png      one bar per material class
    z_diff_by_scenario.csv  -> z_diff_by_scenario.png   one bar per scenario

    python experiments/z_difference_figures.py
    python experiments/z_difference_figures.py --only z_diff_by_class     # rebuild one figure
    python experiments/z_difference_figures.py --out-dir plots_for_text

A bar is `mean_abs_mm`, the average size of |grasp_z_mm - det_z_mm| over that group's picks, with
`sd_abs_mm` drawn as an error bar. The *signed* means in the same CSVs nearly cancel to zero -- the
right result, no systematic offset, but it draws four indistinguishable bars -- so the figures show
the magnitude of the disagreement instead. Which columns are read is set by BAR_COLUMN and
ERROR_COLUMN below.

The error bar's lower cap stops at zero by default: an absolute difference cannot be negative, and
for glass and scenario 6 the SD is larger than the mean, so a symmetric whisker would reach below
the axis into impossible millimetres. See CLIP_ERROR_AT_ZERO.

Titles, axis labels, axis ranges and the name drawn under each bar all live in the EDIT HERE block
below; the plotting code reads them and never invents any of them. Rows are drawn in file order, so
reordering a figure means reordering its CSV.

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

# Which column is the bar height and which is the error bar. The CSVs carry eleven numeric
# columns; the rest are ignored by never being named here.
#
#   mean_abs_mm / sd_abs_mm   the size of the difference, sign thrown away  <- what the report wants
#   mean_mm     / sd_mm       the signed difference, which averages to ~0
#   mean_abs_mm / se_mm       uncertainty of the average rather than the spread of the picks
#
# Switching to the signed `mean_mm` means turning CLIP_ERROR_AT_ZERO off -- a signed difference is
# legitimately negative, so clipping it at zero would hide real data.
BAR_COLUMN = "mean_abs_mm"
ERROR_COLUMN = "sd_abs_mm"

# Clip the error bar's lower cap at zero instead of letting it cross below the axis. Correct for
# the absolute columns, wrong for the signed ones -- see BAR_COLUMN.
CLIP_ERROR_AT_ZERO = True

# Rows to leave out of every figure, matched against the CSVs' `group` column. The `all` row is
# the pooled total over every pick, so drawing it as a bar next to the groups it is made of would
# double-count all of them. Empty the set to plot it anyway.
SKIP_GROUPS = {"all"}


@dataclass
class FigureStyle:
    """How one figure looks. `ylim` is the millimetre axis, which is the one worth fixing by hand.

    ylim/xlim are the *axis lengths*: the range the axis spans. Give a pair to pin it, e.g.
    ylim=(0, 1.3) so both figures can be compared against the same scale, or leave it None to fit
    whatever is in the CSV. A pinned range that the data outgrows is reported on stderr rather
    than silently clipping the bars, counting the error bar's top cap as part of the data.
    """
    title: str
    xlabel: str
    ylabel: str
    ylim: tuple[float, float] | None = (0.0, 1.3)   # millimetre axis; None fits the data
    xlim: tuple[float, float] | None = None         # category axis; None fits the bars
    figsize: tuple[float, float] = (7.0, 4.0)       # inches, the drawn size of the canvas
    tick_rotation: float = 0.0                      # degrees, for long category names
    bar_colour: str = "#4C78A8"
    bar_width: float = 0.72
    value_labels: bool = True                       # print the millimetres above each bar
    value_label_fmt: str = "{:.2f}"                 # these are millimetres, so 2 decimals
    error_colour: str = "#333333"
    error_capsize: float = 4.0                      # width of the whisker's end caps, points


# Both figures keep the same ylim so a bar in one is read at the same scale as a bar in the other.
# The tallest thing drawn is scenario 6 at 0.54 + 0.63 = 1.17 mm, which (0, 1.3) clears.
CLASS_STYLE = FigureStyle(
    title="Satvēriena Z nobīde pa materiālu klasēm",
    xlabel="",
    ylabel="Z nobīde, mm",
    ylim=(0.0, 1.3),
    figsize=(7.0, 4.0),
)

SCENARIO_STYLE = FigureStyle(
    title="Satvēriena Z nobīde pa scenārijiem",
    xlabel="",
    ylabel="Z nobīde, mm",
    ylim=(0.0, 1.3),
    figsize=(7.5, 4.0),
)

# What to draw under a bar instead of the raw CSV text. Anything not listed here is drawn exactly
# as the CSV spells it, so this is a table of overrides, not a restatement of the data -- deleting
# a line falls back to the CSV text.
LABELS: dict[str, str] = {
    # classes
    "glass": "Stikls",
    "metal": "Metāls",
    "paper": "Papīrs",
    "plastic": "Plastmasa",
    # scenarios
    "scenario1": "1. scenārijs",
    "scenario2": "2. scenārijs",
    "scenario3": "3. scenārijs",
    "scenario4": "4. scenārijs",
    "scenario5": "5. scenārijs",
    "scenario6": "6. scenārijs",
}

# ===========================================================================================
# End of the EDIT HERE block.
# ===========================================================================================


@dataclass
class Figure:
    """One CSV -> one PNG of the same name."""
    name: str
    style: FigureStyle

    @property
    def csv_name(self) -> str:
        return f"{self.name}.csv"

    @property
    def png_name(self) -> str:
        return f"{self.name}.png"


FIGURES = [
    Figure("z_diff_by_class", CLASS_STYLE),
    Figure("z_diff_by_scenario", SCENARIO_STYLE),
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


def read_rows(path: Path) -> list[tuple[str, float, float]]:
    """[(group, bar height, error)] in file order, with SKIP_GROUPS left out.

    Only `group`, BAR_COLUMN and ERROR_COLUMN are read, so the CSVs' other columns are ignored
    rather than having to be stripped out of them.
    """
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _require(reader, path, ["group", BAR_COLUMN, ERROR_COLUMN])
        for row in reader:
            group = (row.get("group") or "").strip()
            if not group or group in SKIP_GROUPS:
                continue
            value = _number((row.get(BAR_COLUMN) or "").strip(), path, BAR_COLUMN)
            error = _number((row.get(ERROR_COLUMN) or "").strip(), path, ERROR_COLUMN)
            rows.append((group, value, error))
    if not rows:
        raise SystemExit(f"{path.name}: no data rows left after skipping "
                         f"{', '.join(sorted(SKIP_GROUPS)) or 'nothing'}")
    return rows


def _fmt(value: float) -> str:
    return f"{value:.0f}" if value == int(value) else f"{value:g}"


def error_bars(values: list[float], errors: list[float]) -> list[list[float]]:
    """yerr as [lower, upper]. The lower caps stop at zero when CLIP_ERROR_AT_ZERO is set.

    Both figures plot an absolute difference, which cannot be negative, yet the SD exceeds the
    mean for glass and scenario 6. Drawing the full symmetric whisker there would put its lower
    cap below the axis, in millimetres the quantity cannot take.
    """
    if CLIP_ERROR_AT_ZERO:
        lower = [min(error, value) for value, error in zip(values, errors)]
    else:
        lower = list(errors)
    return [lower, list(errors)]


def _finish(ax, style: FigureStyle, tops: list[float], path: Path) -> None:
    """Ranges, labels and spines. `tops` is bar + error, the highest ink in the figure."""
    if style.ylim is not None:
        ax.set_ylim(*style.ylim)
        tallest = max(tops, default=0.0)
        if tallest > style.ylim[1]:
            print(f"  warning: {path.name} ylim tops out at {_fmt(style.ylim[1])} but the data "
                  f"reaches {tallest:.2f} -- bars are clipped, widen ylim")
    if style.xlim is not None:
        ax.set_xlim(*style.xlim)
    ax.set_title(style.title)
    if style.xlabel:
        ax.set_xlabel(style.xlabel)
    ax.set_ylabel(style.ylabel)
    ax.spines[["top", "right"]].set_visible(False)


def plot_bars(rows, style: FigureStyle, path: Path, dpi: int) -> None:
    """One bar per row, in file order, with its error bar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [group for group, _, _ in rows]
    values = [value for _, value, _ in rows]
    errors = [error for _, _, error in rows]

    fig, ax = plt.subplots(figsize=style.figsize)
    ax.bar(range(len(groups)), values,
           width=style.bar_width, color=style.bar_colour,
           yerr=error_bars(values, errors),
           capsize=style.error_capsize, ecolor=style.error_colour)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([label_for(group) for group in groups],
                       rotation=style.tick_rotation,
                       ha="right" if style.tick_rotation else "center")
    if style.value_labels:
        # Placed above the whisker rather than the bar, so the number never sits on top of a cap.
        for index, (value, error) in enumerate(zip(values, errors)):
            ax.annotate(style.value_label_fmt.format(value),
                        xy=(index, value + error), xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)
    _finish(ax, style, [value + error for value, error in zip(values, errors)], path)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def build(fig: Figure, csv_dir: Path, out_dir: Path, dpi: int) -> Path:
    rows = read_rows(csv_dir / fig.csv_name)
    png = out_dir / fig.png_name
    plot_bars(rows, fig.style, png, dpi)
    return png


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv-dir", default=DEFAULT_CSV_DIR, metavar="DIR",
                        help="where the CSVs are (default: experiments/Good experments)")
    parser.add_argument("--out-dir", default=None, metavar="DIR",
                        help="where the PNGs go (default: alongside the CSVs)")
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
