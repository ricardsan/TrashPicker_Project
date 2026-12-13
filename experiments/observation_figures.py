"""Bar plots of the ordering failures tallied out of the runs' notes.txt files.

Four figures, one per CSV in `Good experments/`, each written beside its CSV under the same name:

    wrong_orders.csv     -> wrong_orders.png      wrong-order picks per scenario
    wrong_objects.csv    -> wrong_objects.png     how often each object was picked too early
    ignored_objects.csv  -> ignored_objects.png   per scenario, the object that should have been
                                                  picked and how often it was skipped -- drawn as
                                                  one cluster per scenario, so a scenario with
                                                  three skipped objects gets three bars
    wrong_classes.csv    -> wrong_classes.png     one bar per true -> predicted class pair, each
                                                  stacked into a segment per scenario

    python experiments/observation_figures.py
    python experiments/observation_figures.py --only wrong_objects     # rebuild one figure
    python experiments/observation_figures.py --out-dir plots_for_text

The CSVs are hand-maintained working copies and the text in them is *not* report prose, so nothing
about how the figures look is derived from the data. Titles, axis labels, axis ranges and the name
drawn under each bar all live in the EDIT HERE block below; the plotting code reads them and never
invents any of them. Rows are drawn in file order, so reordering a figure means reordering its CSV.

Figure style follows robot/experiment_summary.py: Agg backend, no top/right spines, dpi 200.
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


@dataclass
class FigureStyle:
    """How one figure looks. `ylim` is the count axis, which is the one worth fixing by hand.

    ylim/xlim are the *axis lengths*: the range the axis spans. Give a pair to pin it, e.g.
    ylim=(0, 30) so two figures can be compared against the same scale, or leave it None to fit
    whatever is in the CSV. A pinned range that the data outgrows is reported on stderr rather
    than silently clipping the bars.
    """
    title: str
    xlabel: str
    ylabel: str
    ylim: tuple[float, float] | None = None     # count axis; None fits the data
    xlim: tuple[float, float] | None = None     # category axis; None fits the bars
    figsize: tuple[float, float] = (7.0, 4.0)   # inches, the drawn size of the canvas
    tick_rotation: float = 0.0                  # degrees, for long category names
    bar_colour: str = "#4C78A8"                 # ignored by the clustered figure, see COLOURS
    bar_width: float = 0.72
    value_labels: bool = True                   # print the count above each bar
    legend_title: str = ""                      # clustered and stacked figures only
    segment_labels: bool = True                 # stacked figure only: count inside each segment


WRONG_ORDERS_STYLE = FigureStyle(
    title="Nepareizā secībā veiktie satvērieni pa scenārijiem",
    xlabel="",
    ylabel="Satvērienu skaits",
    ylim=(0, 30),
    figsize=(7.0, 4.0),
)

WRONG_OBJECTS_STYLE = FigureStyle(
    title="Par agru satvertie objekti",
    xlabel="",
    ylabel="Par agru veikto satvērienu skaits",
    ylim=(0, 12),
    figsize=(8.5, 4.6),
    tick_rotation=35,
)

IGNORED_OBJECTS_STYLE = FigureStyle(
    title="Izlaistie objekti, kas tika satverti par vēlu",
    xlabel="",
    ylabel="Izlaišanas reižu skaits",
    ylim=(0, 30),
    figsize=(8.0, 4.4),
    legend_title="Izlaistais objekts",
)

WRONG_CLASSES_STYLE = FigureStyle(
    title="Nepareizās klasifikācijas (patiesā → piešķirtā klase)",
    xlabel="",
    ylabel="Nepareizi klasificēto satvērienu skaits",
    ylim=(0, 5),
    figsize=(7.0, 4.2),
    bar_width=0.55,
    legend_title="Scenārijs",
)

# How the two halves of a true -> predicted pair are joined into one bar label.
KEY_JOIN = " → "

# What to draw instead of the raw CSV text, for bar labels, cluster labels and legend entries
# alike. Anything not listed here is drawn exactly as the CSV spells it, so this is a table of
# overrides, not a restatement of the data -- deleting a line falls back to the CSV text.
LABELS: dict[str, str] = {
    # scenarios
    "Scenario 1": "1. scenārijs",
    "Scenario 2": "2. scenārijs",
    "Scenario 3": "3. scenārijs",
    "Scenario 4": "4. scenārijs",
    "Scenario 5": "5. scenārijs",
    "Scenario 6": "6. scenārijs",
    # objects
    "brown glass bottle": "Brūna stikla pudele",
    "blue glass bottle": "Zila stikla pudele",
    "egg carton": "Olu kartona iepakojums",
    "plastic tray": "Plastmasas paplāte",
    "plastic bottle": "Plastmasas pudele",
    "paper cup": "Papīra krūze",
    "cola can": "Alumīnija skārdene",
    "soap box": "Ziepju tvertne",
    "paper roll": "Tualetes papīra rullis",
    "metal jar": "Metāla kafijas bundža",
    "glass jar": "Stikla burka",
    "toilet roll": "Tualetes papīra rullis",
    # material classes. A true -> predicted pair can be overridden whole, e.g.
    # "metal → glass": "Metal read as glass", or left to pick up the halves named here.
    "glass": "Stikls",
    "metal": "Metāls",
    "paper": "Papīrs",
    "plastic": "Plastmasa",
}

# Colour per legend entry: the object for the clustered figure, the scenario for the stacked one.
# Both read this one dict, so an entry appearing twice is the same colour both times. Anything not
# listed takes the next colour off FALLBACK_COLOURS.
COLOURS: dict[str, str] = {
    "glass jar": "#4C78A8",
    "plastic bottle": "#F58518",
    "toilet roll": "#54A24B",
    "cola can": "#E45756",
    "Scenario 4": "#4C78A8",
    "Scenario 5": "#F58518",
    "Scenario 6": "#54A24B",
}

FALLBACK_COLOURS = ["#72B7B2", "#B279A2", "#EECA3B", "#9D755D", "#BAB0AC"]

# ===========================================================================================
# End of the EDIT HERE block.
# ===========================================================================================


@dataclass
class Figure:
    """One CSV -> one PNG, and which columns of it to read."""
    name: str
    style: FigureStyle
    value_field: str
    key_field: str | tuple[str, ...]   # several columns -> one bar per combination, KEY_JOINed
    group_field: str = ""              # set -> one cluster per distinct value
    stacked: bool = False              # with group_field: stack the groups instead of clustering

    @property
    def key_fields(self) -> tuple[str, ...]:
        return (self.key_field,) if isinstance(self.key_field, str) else tuple(self.key_field)

    @property
    def csv_name(self) -> str:
        return f"{self.name}.csv"

    @property
    def png_name(self) -> str:
        return f"{self.name}.png"


# The `documented_takes` column of wrong_orders.csv is ignored by never being named here.
FIGURES = [
    Figure("wrong_orders", WRONG_ORDERS_STYLE,
           key_field="scenario", value_field="wrong_order_picks"),
    Figure("wrong_objects", WRONG_OBJECTS_STYLE,
           key_field="object", value_field="times_picked_too_early"),
    Figure("ignored_objects", IGNORED_OBJECTS_STYLE,
           key_field="expected_object", value_field="times_skipped",
           group_field="scenario"),
    # One row per misclassified detection, so repeated true -> predicted pairs are summed.
    Figure("wrong_classes", WRONG_CLASSES_STYLE,
           key_field=("true_class", "predicted_class"), value_field="count",
           group_field="scenario", stacked=True),
]


def label_for(text: str) -> str:
    """The text to draw for a CSV value. Unknown values are drawn as they are spelled.

    A joined "true -> predicted" key can be overridden whole, or left to fall back to relabelling
    each half, so renaming a class once fixes it in every pair the class appears in.
    """
    if text in LABELS:
        return LABELS[text]
    if KEY_JOIN in text:
        return KEY_JOIN.join(LABELS.get(part, part) for part in text.split(KEY_JOIN))
    return text


def colour_for(key: str, assigned: dict[str, str]) -> str:
    """A stable colour per object: COLOURS first, then FALLBACK_COLOURS in order of appearance."""
    if key in COLOURS:
        return COLOURS[key]
    if key not in assigned:
        assigned[key] = FALLBACK_COLOURS[len(assigned) % len(FALLBACK_COLOURS)]
    return assigned[key]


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


def read_rows(path: Path, fig: Figure) -> list[tuple[str, str, float]]:
    """[(group, key, value)] in file order. group is "" for the unclustered figures.

    Only the columns named on `fig` are read, so extra columns in the CSV are ignored rather than
    having to be stripped out of it.
    """
    wanted = [*fig.key_fields, fig.value_field] + ([fig.group_field] if fig.group_field else [])
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _require(reader, path, wanted)
        for row in reader:
            parts = [(row.get(name) or "").strip() for name in fig.key_fields]
            key = KEY_JOIN.join(parts) if all(parts) else ""
            if not key:
                continue
            group = (row.get(fig.group_field) or "").strip() if fig.group_field else ""
            value = _number((row.get(fig.value_field) or "").strip(), path, fig.value_field)
            rows.append((group, key, value))
    if not rows:
        raise SystemExit(f"{path.name}: no data rows")
    return rows


def _fmt(value: float) -> str:
    return f"{value:.0f}" if value == int(value) else f"{value:g}"


def _finish(ax, style: FigureStyle, values: list[float], path: Path) -> None:
    """The axis work the two plotters share: ranges, labels, spines."""
    if style.ylim is not None:
        ax.set_ylim(*style.ylim)
        tallest = max(values, default=0)
        if tallest > style.ylim[1]:
            print(f"  warning: {path.name} ylim tops out at {_fmt(style.ylim[1])} but the data "
                  f"reaches {_fmt(tallest)} -- bars are clipped, widen ylim")
    if style.xlim is not None:
        ax.set_xlim(*style.xlim)
    ax.set_title(style.title)
    if style.xlabel:
        ax.set_xlabel(style.xlabel)
    ax.set_ylabel(style.ylabel)
    ax.spines[["top", "right"]].set_visible(False)


def plot_simple_bars(rows, style: FigureStyle, path: Path, dpi: int) -> None:
    """One bar per row, in file order. Rows worth 0 draw as an empty slot on the axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [key for _, key, _ in rows]
    values = [value for _, _, value in rows]

    fig, ax = plt.subplots(figsize=style.figsize)
    bars = ax.bar(range(len(keys)), values, width=style.bar_width, color=style.bar_colour)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([label_for(key) for key in keys],
                       rotation=style.tick_rotation,
                       ha="right" if style.tick_rotation else "center")
    if style.value_labels:
        ax.bar_label(bars, labels=[_fmt(value) for value in values], padding=2, fontsize=9)
    _finish(ax, style, values, path)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_grouped_bars(rows, style: FigureStyle, path: Path, dpi: int) -> None:
    """One cluster per group, one bar per row inside it.

    Clusters hold different numbers of bars (one scenario skipped three objects, the rest one
    each), so the bars of a cluster are packed adjacent at a constant width and the pack is
    centred on the cluster's tick. A fixed slot grid would instead park a lone bar at the left
    edge of its slot, reading as though it belonged to the neighbouring cluster.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups: dict[str, list[tuple[str, float]]] = {}
    for group, key, value in rows:
        groups.setdefault(group, []).append((key, value))

    width = style.bar_width
    widest = max(len(items) for items in groups.values())
    pitch = widest * width + 0.6          # cluster centre to cluster centre, leaving a gap

    assigned: dict[str, str] = {}
    seen: dict[str, str] = {}             # object -> colour, for the legend, in first-seen order
    values: list[float] = []
    fig, ax = plt.subplots(figsize=style.figsize)
    for index, (group, items) in enumerate(groups.items()):
        centre = index * pitch
        for offset, (key, value) in enumerate(items):
            x = centre + (offset - (len(items) - 1) / 2) * width
            colour = colour_for(key, assigned)
            seen.setdefault(key, colour)
            bar = ax.bar(x, value, width=width, color=colour)
            values.append(value)
            if style.value_labels:
                ax.bar_label(bar, labels=[_fmt(value)], padding=2, fontsize=9)

    ax.set_xticks([index * pitch for index in range(len(groups))])
    ax.set_xticklabels([label_for(group) for group in groups],
                       rotation=style.tick_rotation,
                       ha="right" if style.tick_rotation else "center")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in seen.values()]
    ax.legend(handles, [label_for(key) for key in seen],
              title=style.legend_title or None, frameon=False, fontsize=9)
    _finish(ax, style, values, path)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_stacked_bars(rows, style: FigureStyle, path: Path, dpi: int) -> None:
    """One bar per key, cut into a segment per group, with repeated rows summed into a segment.

    The CSV behind this one holds a row per detection rather than a row per bar, so a pair seen
    twice in the same scenario has to add up rather than overwrite. Segments are stacked in the
    order the groups first appear across the whole file, not per bar, so a group sits at the same
    height in every bar it is part of and the bars can be read against each other.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = list(dict.fromkeys(group for group, _, _ in rows))
    totals: dict[str, dict[str, float]] = {}
    for group, key, value in rows:
        totals.setdefault(key, {})
        totals[key][group] = totals[key].get(group, 0.0) + value

    assigned: dict[str, str] = {}
    seen: dict[str, str] = {}             # group -> colour, for the legend, in stacking order
    tops: list[float] = []
    fig, ax = plt.subplots(figsize=style.figsize)
    for x, (key, segments) in enumerate(totals.items()):
        bottom = 0.0
        for group in order:
            value = segments.get(group, 0.0)
            if not value:
                continue
            colour = colour_for(group, assigned)
            seen.setdefault(group, colour)
            ax.bar(x, value, width=style.bar_width, bottom=bottom, color=colour)
            if style.segment_labels:
                ax.text(x, bottom + value / 2, _fmt(value), ha="center", va="center",
                        fontsize=9, color="white")
            bottom += value
        if style.value_labels:
            ax.text(x, bottom, _fmt(bottom), ha="center", va="bottom", fontsize=9)
        tops.append(bottom)

    ax.set_xticks(range(len(totals)))
    ax.set_xticklabels([label_for(key) for key in totals],
                       rotation=style.tick_rotation,
                       ha="right" if style.tick_rotation else "center")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in seen.values()]
    ax.legend(handles, [label_for(group) for group in seen],
              title=style.legend_title or None, frameon=False, fontsize=9)
    _finish(ax, style, tops, path)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def build(fig: Figure, csv_dir: Path, out_dir: Path, dpi: int) -> Path:
    rows = read_rows(csv_dir / fig.csv_name, fig)
    png = out_dir / fig.png_name
    if fig.stacked:
        plot_stacked_bars(rows, fig.style, png, dpi)
    elif fig.group_field:
        plot_grouped_bars(rows, fig.style, png, dpi)
    else:
        plot_simple_bars(rows, fig.style, png, dpi)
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
