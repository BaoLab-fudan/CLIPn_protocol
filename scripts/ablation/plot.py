"""Editable two-panel Figure 5 from the 241 aggregate results. No manuscript assets required."""
import matplotlib as mpl
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Circle, Rectangle
import pandas as pd

from .design import ARMS, LEVELS
from .score import summarize

INK = "#252525"
LABELS = ("Profile removal", "Category removal", "Matched profile removal")
CURVES = ("#198458", "#CE624D", "#4D61AD")
FILL = ("#B3DCCA", "#FAD5C9", "#C0CCF1")
MEDIAN = ("#11543D", "#963825", "#2F4282")
MARKERS = ("^", "D", "s")


def _line(ax, x, y, color=INK, width=0.6, **kw):
    ax.plot(x, y, color=color, linewidth=width, solid_capstyle="butt", **kw)


def _strategies(ax):
    colors = ("#E68751", "#2F928B", "#6D91C7", "#AE6998")
    pale = ("#EADBD2", "#CDDDDC", "#D7DDE5", "#E1D6DE")
    _line(ax, [19.87, 281.87], [131.67] * 2, "#888888", 0.45)
    for k, (title, rule, count) in enumerate([
        ("1   Profile removal within categories",
         "Randomly remove profiles from each category, retaining at least one per category.",
         "All 4 categories retained"),
        ("2   Category removal within datasets",
         "In each dataset, remove all profiles of each selected category.", "2 categories retained"),
    ]):
        top = 44.07 + k * 99.5
        ax.text(24.87, top, title, weight="bold")
        ax.text(24.87, top + 10, rule)
        for row, category in enumerate("ABCD"):
            y = top + 21 + row * 10.8
            ax.text(55.87, y + 2.1, f"Class {category}", ha="right")
            for col in range(5):
                kept = row in (0, 2) if k else col in ((0, 3), (1, 4), (1, 2), (0, 4))[row]
                x = 72.87 + col * 12.5
                ax.add_patch(Circle((x, y), 3.43, color=colors[row], lw=0))
                ax.add_patch(Circle((x + 119, y), 3.43, color=colors[row] if kept else pale[row], lw=0))
        y = top + 37.2
        _line(ax, [137.87, 175.87], [y, y], width=0.85)
        _line(ax, [170.47, 175.87, 170.47], [y - 3.9, y, y + 3.9], width=0.85)
        for x, stage, note in [(97.87, "Original", "One dot per profile"), (216.87, "After removal", count)]:
            ax.text(x, top + 67, stage, ha="center")
            ax.text(x, top + 76, note, ha="center")


def _chart(ax, summary):
    stats = summary.set_index(["p", "arm"])

    def x(p):
        return 351.87 + 190 * p / 80

    def y(v):
        return 205.07 - 1.49 * v

    def marker(i, u, v):
        ax.plot(u, v, marker=MARKERS[i], ls="none", color=CURVES[i],
                ms=(4.5, 3.05, 3.64)[i], mec="white", mew=0.44, zorder=7)

    for i, start in enumerate((321.87, 396.19, 477.85)):
        _line(ax, [start, start + 14], [44.07] * 2, CURVES[i], 0.92, ls="--" if i == 2 else "-")
        marker(i, start + 7, 44.07)
        ax.text(start + 18, 46.15, LABELS[i])
    left, right = 340.87, 561.87
    ax.add_patch(Rectangle((left, y(100)), right - left, 149, fc="#F6F7F8", lw=0))
    for value in range(0, 101, 20):
        if value:
            _line(ax, [left, right], [y(value)] * 2, "#D4DBDF", 0.36)
        ax.text(left - 4.3, y(value) + 2.07, str(value), ha="right")
    _line(ax, [left, left, right], [y(100), y(0), y(0)], width=0.56)
    for p in (0, *LEVELS):
        _line(ax, [x(p)] * 2, [y(0), y(0) + 2.5], width=0.5)
        ax.text(x(p), 214.47, str(p), ha="center")
    ax.text((left + right) / 2, 225.07, "Removal level, p (%)", ha="center")
    ax.text(318.6, y(50), "Compound-level accuracy (%)", ha="center", va="center", rotation=90)

    # Box centers are grouped. The three means share the exact nominal x-coordinate.
    baseline = stats.loc[(0, "baseline"), "compound_pct_mean"]
    for i, arm in enumerate(ARMS):
        values = [baseline]
        for p in LEVELS:
            row = stats.loc[(p, arm)]
            values.append(row.compound_pct_mean)
            u = x(p) + (-10.2, 0, 10.2)[i]
            half = (4.2, 4.8, 4.2)[i]
            edge = ("#267959", "#CE624D", "#4D61AD")[i]
            for end, inner in [(row.compound_pct_min, row.compound_pct_q1),
                               (row.compound_pct_max, row.compound_pct_q3)]:
                _line(ax, [u, u], [y(inner), y(end)], edge, 0.48)
                cap = half * (0.94 if i == 1 else 0.68)
                _line(ax, [u - cap, u + cap], [y(end)] * 2, edge, 0.64)
            lo, hi = y(row.compound_pct_q1), y(row.compound_pct_q3)
            ax.add_patch(Rectangle((u - half, hi), 2 * half, lo - hi, fc=FILL[i], ec=edge,
                                   alpha=1 if i == 1 else 0.81, lw=0.5, zorder=3 if i == 1 else 5))
            _line(ax, [u - half, u + half], [y(row.compound_pct_median)] * 2, MEDIAN[i], 0.7, zorder=6)
            marker(i, x(p), y(row.compound_pct_mean))
        for color, width in [("white", 1.56), (CURVES[i], 0.92)]:
            _line(ax, [x(p) for p in (0, *LEVELS)], [y(v) for v in values], color, width,
                  ls="--" if i == 2 else "-", zorder=4 if color == "white" else 4.1)
    ax.plot(x(0), y(baseline), "o", color=INK, ms=4, mec="white", mew=0.48, zorder=7)


def render(directory):
    stats = summarize(pd.read_csv(directory / "runs.csv"))
    families = {f.name for f in font_manager.fontManager.ttflist}
    face = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in families)
    with mpl.rc_context({"font.family": face, "font.size": 6, "text.color": INK,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "clipn-figure5"}):
        fig = plt.figure(figsize=(586 / 72, 245 / 72))
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 586), ylim=(245, 0))
        ax.set_axis_off()
        for x, w, header, body, letter, title in [
            (12.87, 282, "#A0CEA3", "#EBEBEB", "a", "Removal strategies"),
            (308.87, 264, "#A7D5ED", "white", "b", "Ablation results"),
        ]:
            ax.add_patch(Rectangle((x, 13.07), w, 219, fc=body, lw=0))
            ax.add_patch(Rectangle((x, 13.07), w, 19, fc=header, lw=0))
            ax.add_patch(Rectangle((x, 13.07), w, 219, fc="none", ec="#888888", lw=0.45))
            ax.text(x + 10, 24.87, letter)
            ax.text(x + 25, 24.87, title)
        _strategies(ax)
        _chart(ax, stats)
        fig.savefig(directory / "figure5.pdf", metadata={"CreationDate": None})
        svg = directory / "figure5.svg"
        fig.savefig(svg, metadata={"Date": None})
        svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))
        plt.close(fig)
    print(f"Reproduced Figure 5 using {face} in {directory}")
