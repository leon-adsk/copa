"""
figures.py - the graphs of the slides, drawn with the code of the Colab notebook (analysis/charts.py).

Same data, same rules, same colours as the notebook; nothing is computed here. Some graphs are only drawn at slide size
(bigger letters) or show one export instead of two. Called by build_deck.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import charts as c  # noqa: E402

f, q = c.f, c.q
_NOW = {"path": None, "size": None}


def _save(fig):
    """The notebook shows a graph; here it is saved. The slide title says what the graph title said, so that is left out."""
    if fig._suptitle is not None:
        fig._suptitle.set_text("")
    if len(fig.axes) == 1:
        fig.axes[0].set_title("")
    if _NOW["size"]:
        fig.set_size_inches(*_NOW["size"])
        fig.tight_layout()
    fig.savefig(_NOW["path"], dpi=220, bbox_inches="tight")
    plt.close(fig)


c._show = _save
c.print = lambda *a, **k: None                         # the notebook prints a line below some graphs; not needed here


def _notebook(path, size, fn, *args):
    _NOW["path"], _NOW["size"] = path, size
    fn(*args)


def overview(path):
    """One cycle (notebook: Overview), five signals, at slide size."""
    t0, t1 = c.window("30.10.2026 04:00", "4.4 hours")
    a = c.listed(t0, t1)
    names = {"air": f.CA, "power": f.PW, "stops": f.SPEED, "weight": f.FW, "defects": "defective bottles per 1,000 (from " + f.DEFECTIVE + ")"}
    with plt.rc_context({**c.STYLE, "font.size": 10}):
        fig, axes = plt.subplots(5, 1, figsize=(8.4, 5.4), sharex=True, height_ratios=[1.1, 1, 0.8, 1.1, 1])
        for ax, what in zip(axes, names):
            c._panel(ax, what, t0, t1, a, title=False, ylabel="")
            for t in ax.texts[:]:
                if "red marks" in t.get_text():
                    t.remove()
            ax.set_title(names[what], fontsize=9, color=c.INK2, fontweight="normal", pad=3)
            ax.tick_params(labelsize=9)
        c._time_axis(axes[-1], t0, t1)
        axes[-1].xaxis.set_major_locator(mdates.MinuteLocator(byminute=[0, 30]))
        fig.tight_layout(h_pad=0.5)
        _NOW["path"], _NOW["size"] = path, None
        _save(fig)


MAIN = {1: "air", 2: "power", 3: "stops", 4: "weight", 5: "defects", 6: "weight close", 7: "weight close", 8: "defects"}
SHOWN = {"air": f.CA, "power": f.PW, "stops": f.SPEED, "weight": f.FW, "weight close": f.FW + " (black: median of 3 min)",
         "defects": "defective per 1,000 (from ProductData_DefectiveCount)"}


def eight_kinds(path):
    """The eight kinds up close: the main signal of each, at the example time of Step 5 of the notebook."""
    with plt.rc_context({**c.STYLE, "font.size": 10}):
        fig, axes = plt.subplots(2, 4, figsize=(12.4, 5.3))
        for ax, k in zip(axes.flat, f.KINDS):
            t0, t1 = c.window(c.EXAMPLE[k], "25 minutes")
            a = c.listed(t0, t1)
            c._panel(ax, MAIN[k], t0, t1, a[a["kind"] == k], title=False, numbers=False, ylabel="")
            for t in ax.texts[:]:
                t.remove()
            c._time_axis(ax, t0, t1, label=False)
            ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=range(0, 60, 10)))
            ax.tick_params(labelsize=9)
            name = f.KINDS[k] if k != 8 else "Many defective bottles\nand fill weight jumps"
            ax.text(0, 1.13, f"{f.CIRCLE[k]} {name}", transform=ax.transAxes, fontsize=12, color=f.COLOR[k], fontweight="bold", va="bottom")
            ax.text(0, 1.02, SHOWN[MAIN[k]], transform=ax.transAxes, fontsize=7.5, color=c.INK2, va="bottom")
        fig.tight_layout(h_pad=2.6, w_pad=1.2)
        _NOW["path"], _NOW["size"] = path, None
        _save(fig)


def cycles_first(path):
    """Notebook Step 8, export of 04.11.2026 only: one row per cycle, x = minutes after the compressed-air anomaly."""
    e = f.E1
    with plt.rc_context({**c.STYLE, "font.size": 10}):
        fig, ax = plt.subplots(figsize=(7.6, 5.2))
        a = f.anomalies(e)
        a = a[a["start"] < f.CLEAN_START]
        p = f.place(e, a["start"])
        for k, n, x, m in zip(a["kind"], p["cycle"], p["minute"], a["minutes"]):
            if n >= 0:
                ax.barh(n + 1, max(m, 2.2), left=x, height=0.82, color=f.COLOR[k], lw=0)
        last = int(f.cycles(e)["cycle"].max()) + 1
        for k, m in q.places().items():
            ax.text(m + 4, 0.1, f.CIRCLE[k], ha="center", va="bottom", fontsize=14, color=f.COLOR[k], fontweight="bold")
        ax.set_ylim(last + 0.8, 0.4)
        ax.set_xlim(-6, 242)
        ax.set_xticks(range(0, 241, 30))
        ax.set_xlabel("minutes after the compressed-air anomaly ① (time of the simulation)")
        ax.set_ylabel("cycle 1 to 35 (29.10. to 04.11. 10:50)")
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        _NOW["path"], _NOW["size"] = path, None
        _save(fig)


def per_day(path):
    """Notebook Step 4 (fig_per_day) at slide size; the columns are labelled with the day only, so that they do not overlap."""
    a = pd.concat([f.anomalies(e) for e in (f.E1, f.E2)])
    day = a["start"].dt.strftime("%d.%m.")
    day = day.where(~((a["start"] < f.CLEAN_START) & (a["start"] >= pd.Timestamp("2026-11-04"))), "04.11.\n<10:50")
    day = day.where(~((a["start"] >= f.CLEAN_END) & (a["start"] < pd.Timestamp("2026-11-05"))), "04.11.\n>15:00")
    cols = [f"{d:%d.%m.}" for d in pd.date_range("2026-10-29", "2026-11-03")] + ["04.11.\n<10:50", "CLEAN", "04.11.\n>15:00"] \
        + [f"{d:%d.%m.}" for d in pd.date_range("2026-11-05", "2026-11-20")]
    M = pd.crosstab(a["kind"].to_numpy(), day.to_numpy()).reindex(index=list(f.KINDS), columns=cols, fill_value=0).to_numpy(float)
    short = [x[:2] if "\n" not in x else x.replace("04.11.", "04") for x in cols]
    short[cols.index("CLEAN")] = "clean"
    with plt.rc_context({**c.STYLE, "font.size": 10}):
        fig, ax = plt.subplots(figsize=(12.2, 3.75))
        c._heat(ax, M, c._kind_labels(), short, vmax=10, row_colors=[f.COLOR[k] for k in f.KINDS])
        for t in ax.texts:
            t.set_fontsize(10)
        ax.tick_params(axis="x", labelsize=9)
        ax.tick_params(axis="y", labelsize=10.5)
        ax.add_patch(plt.Rectangle((6.5, -0.5), 1, 8, fill=False, ec=c.GREEN, lw=2.5))
        ax.set_xlabel("day, 29.10. to 20.11.2026 (04 <10:50 = until the clean window, 04 >15:00 = start of the second export)", fontsize=10)
        fig.tight_layout()
        _NOW["path"], _NOW["size"] = path, None
        _save(fig)


def draw_all(folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    p = {n: folder / f"{n}.png" for n in ("overview", "eight_kinds", "cycles", "per_day", "forecast", "data")}
    overview(p["overview"])
    eight_kinds(p["eight_kinds"])
    cycles_first(p["cycles"])
    per_day(p["per_day"])
    _notebook(p["forecast"], (12.2, 3.3), c.fig_forecast, "18.11.2026 23:00", "2 days")
    _notebook(p["data"], (12.2, 1.75), c.fig_data)
    return p


if __name__ == "__main__":
    print(draw_all(Path(sys.argv[1] if len(sys.argv) > 1 else "presentation/img")))
