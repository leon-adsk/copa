"""
charts.py - every graph of the notebook. Each function can be called on its own; time graphs take START and ZOOM.

    START  for example "30.10.2026 04:00" (also "30.10. 04:00" or "2026-10-30 04:00")
    ZOOM   for example "30 minutes", "4 hours", "1 day", "all days"
"""
from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
import warnings

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import findings as f
import questions as q

warnings.filterwarnings("ignore", message="Glyph")
LINK = "https://colab.research.google.com/github/leon-adsk/copa/blob/jbt/notebooks/anomaly_findings_colab.ipynb"
INK, INK2, MUTED, GRID = "#1a1a19", "#52514e", "#898781", "#e1e0d9"
BLUE, GREEN, RED, GREY = "#2a78d6", "#0ca30c", "#d03b3b", "#b9b8b0"
STYLE = {"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
         "axes.labelsize": 10.5, "axes.labelcolor": INK2, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8, "axes.spines.top": False,
         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
         "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "legend.frameon": False,
         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 100}
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f7fb", "#cfe0f5", "#7fb0e6", "#2a78d6"])
BLUES_TEXT = 0.72                                       # white numbers on cells darker than this


# =============================================================================== start, newest version
_STATE = {"tried": set()}


def _git(*args):
    return subprocess.run(["git", "-C", str(f.REPO), *args], capture_output=True, text=True, timeout=60, env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"})


def _order(version: str) -> tuple:                      # "2026-12-01 v3" -> ("2026-12-01", 3)
    m = re.match(r"(\S+) v(\d+)", version)
    return (m.group(1), int(m.group(2))) if m else (version, 0)


def _note(html: str) -> None:
    try:
        from IPython.display import HTML, display
        display(HTML(f'<div style="background:#fff3cd;color:#5c4400;border:1px solid #e0b94f;border-radius:6px;padding:10px 14px;margin:4px 0">{html}</div>'))
    except Exception:
        print(re.sub("<[^>]+>", "", html))


def start(notebook_version: str) -> None:
    """Called by every cell. On Colab: use the newest code from GitHub, and say so if this notebook page itself is old."""
    if os.path.isdir("/content") and "google.colab" in sys.modules and notebook_version not in _STATE["tried"]:
        tried = _STATE["tried"] | {notebook_version}
        _STATE["tried"] = tried
        try:
            if _git("fetch", "--depth", "1", "origin", "jbt").returncode == 0:
                _git("reset", "--hard", "FETCH_HEAD")
            if (f.HERE / "VERSION").read_text().strip() != f.VERSION:
                for m in ("findings", "questions", "charts"):
                    importlib.reload(sys.modules[m])
                sys.modules["charts"]._STATE["tried"] = tried
        except Exception:
            pass
    newest = sys.modules["findings"].VERSION
    if _order(newest) > _order(notebook_version):
        _note(f"This notebook page is the version <b>{notebook_version}</b>, the newest is <b>{newest}</b>. The graph below is drawn with the newest code, "
              f'but texts can be old: <a href="{LINK}" target="_blank"><b>open the newest notebook</b></a>.')
    elif _order(newest) < _order(notebook_version):
        _note(f"This notebook page (<b>{notebook_version}</b>) is newer than the code it can reach (<b>{newest}</b>). Push to GitHub, wait 5 minutes and run it again.")


# =============================================================================== time frames
FIRST, LAST = pd.Timestamp("2026-10-29 06:50"), pd.Timestamp("2026-11-20 11:00")


class Say(Exception):
    """A plain message instead of a red traceback."""
    def _render_traceback_(self):
        return [str(self)]


def when(text: str) -> pd.Timestamp:
    t = str(text).strip()
    m = re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})?\s*(\d{1,2}:\d{2}(?::\d{2})?)?$", t)
    if m:
        d, mo, y, hm = m.groups()
        return pd.Timestamp(f"{y or 2026}-{int(mo):02d}-{int(d):02d} {hm or '00:00'}")
    return pd.Timestamp(t)


def span(text: str) -> pd.Timedelta | None:
    t = str(text).strip().lower().replace(",", ".")
    if t.startswith("all"):
        return None
    m = re.match(r"^([\d.]+)\s*(min|minute|minutes|h|hour|hours|d|day|days)?", t)
    n, unit = float(m.group(1)), (m.group(2) or "hours")
    return pd.Timedelta(minutes=n * {"m": 1, "h": 60, "d": 1440}[unit[0]])


def window(start_text: str, zoom: str, first=FIRST, last=LAST) -> tuple[pd.Timestamp, pd.Timestamp]:
    try:
        d = span(zoom)
        t0 = first if d is None else max(when(start_text), first)
        t1 = last if d is None else min(t0 + d, last)
    except Exception:
        raise Say(f'Please write START like "30.10.2026 04:00" and ZOOM like "4 hours" (now: "{start_text}", "{zoom}").')
    if t1 <= t0:
        raise Say(f"START is outside the data. It runs from {first:%d.%m.%Y %H:%M} to {last:%d.%m.%Y %H:%M}.")
    return t0, t1


def _slice(t0, t1):
    w = pd.concat([f.table(e).loc[t0:t1] for e in (f.E1, f.E2)])
    o = pd.concat([f.signals(e).loc[t0:t1] for e in (f.E1, f.E2)])
    keep = ~w.index.duplicated()
    return w[keep], o[keep]


def listed(t0, t1) -> pd.DataFrame:
    a = pd.concat([f.anomalies(e) for e in (f.E1, f.E2)])
    return a[(a["end"] >= t0) & (a["start"] <= t1)].sort_values("start").reset_index(drop=True)


def _time_axis(ax, t0, t1, label=True):
    d = t1 - t0
    ax.set_xlim(t0, t1)
    if d <= pd.Timedelta(hours=36):
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=12))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        days = f"{t0:%d.%m.%Y}" if t0.date() == t1.date() else f"{t0:%d.%m.} to {t1:%d.%m.%Y}"
        if label:
            ax.set_xlabel(f"time of day, {days}")
    elif d <= pd.Timedelta(days=4):
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 6 if d <= pd.Timedelta(days=2.2) else 12)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.\n%H:%M"))
        if label:
            ax.set_xlabel("date and time (2026)")
    else:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1 if d <= pd.Timedelta(days=13) else 2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))
        if label:
            ax.set_xlabel("date (2026)")


def _count_line(a: pd.DataFrame, t0, t1) -> str:
    n = a["kind"].value_counts()
    inside = ", ".join(f"{f.CIRCLE[k]} {n[k]}" for k in f.KINDS if k in n.index)
    return f"{t0:%d.%m.%Y %H:%M} to {t1:%d.%m.%Y %H:%M}: {len(a)} anomalies" + (f" ({inside})" if len(a) else "")


def _legend(fig, kinds=f.KINDS, y=-0.005, ncol=4):
    fig.legend(handles=[Patch(color=f.COLOR[k], alpha=0.45, label=f"{f.CIRCLE[k]} {f.KINDS[k]}") for k in kinds], loc="upper center",
               bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=10.5, columnspacing=1.6, handlelength=1.4)


def _show(fig):
    plt.show()
    plt.close(fig)


# =============================================================================== one panel = one variable over time
def _normal(col: str) -> tuple[float, float]:
    x = f.signals(f.E1).loc[f.CLEAN_START:, col]
    return float(x.min()), float(x.max())


PANEL = {"air": (f"Compressed air   {f.CA}", (1,)), "power": (f"Power   {f.PW}", (2,)), "stops": (f"Machine speed   {f.SPEED}", (3,)),
         "weight": (f"Fill weight   {f.FW}", (4, 6, 7, 8)), "weight close": (f"Fill weight   {f.FW}", (4, 6, 7, 8)),
         "defects": (f"Defective bottles per 1,000   from {f.DEFECTIVE}", (5, 8))}


def _shade(ax, a, kinds, t0, t1, numbers=True):
    b = a[a["kind"].isin(kinds)]
    few = len(b) <= 28
    least = (t1 - t0) * 0.0022                          # always visible, also in long time frames
    for k, s, e in b[["kind", "start", "end"]].itertuples(index=False):
        mid = s + (e - s) / 2
        half = max((e - s) / 2, least)
        if len(b) > 60:                                 # many: only a small mark above the curve
            ax.plot([mid, mid], [0.93, 1.0], transform=ax.get_xaxis_transform(), color=f.COLOR[k], lw=1.6, solid_capstyle="butt", zorder=4)
            continue
        ax.axvspan(max(mid - half, t0), min(mid + half, t1), color=f.COLOR[k], alpha=0.22 if few else 0.45, lw=0, zorder=0)
        if numbers and few and t0 <= mid <= t1:
            ax.text(mid, 0.985, f.CIRCLE[k], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=14, color=f.COLOR[k], fontweight="bold", zorder=5)


def _line(ax, x: pd.Series, color, long, **kw):
    if long:                                            # long time frame: lowest to highest value of every 10 minutes
        g = x.resample("10min")
        ax.fill_between(g.min().index, g.min(), g.max(), color=color, alpha=0.75, lw=0, step="post")
    else:
        ax.plot(x.index, x, color=color, lw=kw.pop("lw", 0.9), **kw)


def _panel(ax, what, t0, t1, a, title=True, numbers=True, ylabel="value"):
    w, o = _slice(t0, t1)
    long = (t1 - t0) > pd.Timedelta(hours=30)
    run = w["machine"] == f.RUNNING
    name, kinds = PANEL[what]
    _shade(ax, a, kinds, t0, t1, numbers)
    if what == "air":
        ax.axhspan(*_normal("air running"), color=GREEN, alpha=0.13, lw=0)
        _line(ax, w[f.CA].where(w["machine"] == f.STOPPED), MUTED, long)
        _line(ax, w[f.CA].where(run), BLUE, long)
        ax.set_ylim(0, 44)
    elif what == "power":
        ax.axhspan(*_normal("power running"), color=GREEN, alpha=0.13, lw=0)
        _line(ax, w[f.PW].where(w["machine"] == f.STOPPED), MUTED, long)
        _line(ax, w[f.PW].where(run), BLUE, long)
        ax.set_ylim(3, 14.2)
    elif what == "stops":
        s = pd.concat([f.stops(f.table(e)).assign(short=lambda d, e=e: d["seconds"] <= f.SHORT_STOP_S[e]) for e in (f.E1, f.E2)])
        s = s[(s["start"] >= t0) & (s["start"] <= t1)]
        if long:
            n = pd.Series(1, index=pd.DatetimeIndex(s.loc[s["short"], "start"])).resample("10min").sum()
            ax.bar(n.index, n, width=10 / 1440, color=RED, align="edge")
            ax.set_ylim(0, max(32, n.max() * 1.15 if len(n) else 0))
            ylabel = "short stops\nin 10 minutes"
        else:
            ax.plot(w.index, w[f.SPEED].where(w[f.SPEED] < 1100), color=BLUE, lw=0.9, drawstyle="steps-post")
            x = s[s["short"]]
            ax.scatter(x["start"], np.full(len(x), -90), marker="|", s=90, color=RED, lw=1.4, zorder=4)
            ax.set_ylim(-190, 1380)
            ax.set_yticks([0, 990])
            ax.text(0.004, 0.02, "red marks = stops shorter than 10 s", transform=ax.transAxes, fontsize=9, color=RED, va="bottom")
    elif what in ("weight", "weight close"):
        ax.axhspan(*_normal("weight"), color=GREEN, alpha=0.13, lw=0)
        _line(ax, w[f.FW].where(run), BLUE, long)
        if what == "weight close":
            if not long:
                ax.plot(o.index, o["level"], color=INK, lw=1.6, label="middle value of the last 3 minutes")
            ax.set_ylim(493, 509)
        else:
            ax.set_ylim(480, 525)
    else:
        ax.axhspan(*_normal("defective"), color=GREEN, alpha=0.13, lw=0)
        x = o["defective"]
        if long:
            g = x.resample("10min").max()
            ax.bar(g.index, g, width=10 / 1440, color=BLUE, align="edge")
        else:
            ax.plot(x.index, x, color=BLUE, lw=1.1)
        ax.set_ylim(0, max(260, np.nan_to_num(x.max()) * 1.25))
    ax.set_ylabel(ylabel, fontsize=10)
    if title:
        ax.set_title(name, fontsize=10.5, fontweight="normal", color=INK)


def _clean_band(ax, t0, t1):
    if t1 >= f.CLEAN_START and t0 <= f.CLEAN_END:
        ax.axvspan(max(t0, f.CLEAN_START), min(t1, f.CLEAN_END), color=GREEN, alpha=0.10, lw=0, zorder=0)


# =============================================================================== graphs
def fig_moment(START: str, ZOOM: str, title: str | None = None):
    """All five signals for any time frame, with every anomaly we found."""
    t0, t1 = window(START, ZOOM)
    a = listed(t0, t1)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(5, 1, figsize=(15, 11), sharex=True, height_ratios=[1.1, 1, 0.8, 1.1, 1])
        for ax, what in zip(axes, ("air", "power", "stops", "weight", "defects")):
            _panel(ax, what, t0, t1, a)
            _clean_band(ax, t0, t1)
        _time_axis(axes[-1], t0, t1)
        fig.suptitle(title or "All signals, with every anomaly we found", x=0.01, ha="left", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=(0, 0.02, 1, 0.985), h_pad=0.6)
        _legend(fig, y=0.02)
        _show(fig)
    print(_count_line(a, t0, t1) + ".  Green band = values seen in the clean window while running.  Blue = machine running, grey = stopped.")


NORMAL_AT = pd.Timestamp("2026-11-04 12:40:30")            # the 25 minutes of the clean window in which the machine runs most
EXAMPLE = {1: "30.10.2026 04:07", 2: "30.10.2026 04:36", 3: "30.10.2026 05:03", 4: "30.10.2026 05:34", 5: "30.10.2026 06:07", 6: "30.10.2026 06:38",
           7: "30.10.2026 07:02", 8: "30.10.2026 07:32"}
YLABEL = {"air": f"Compressed air\n{f.CA}", "power": f"Power\n{f.PW}", "stops": f"Machine speed\n{f.SPEED}", "weight": f"Fill weight\n{f.FW}", "weight close": f"Fill weight\n{f.FW}",
          "defects": "Defective bottles per 1,000\n(Sim/Global/M7.Admin.\nProductData_DefectiveCount)"}
SHOWN = {1: ["air"], 2: ["power"], 3: ["stops"], 4: ["weight"], 5: ["defects", "weight close"], 6: ["weight close"], 7: ["weight close"], 8: ["defects", "weight"]}


def fig_kind(kind: int, START: str, ZOOM: str = "25 minutes"):
    """One kind of anomaly up close: left normal (clean window), right the chosen time frame, same scale."""
    t0, t1 = window(START, ZOOM)
    d = t1 - t0
    n0 = NORMAL_AT if d <= pd.Timedelta(hours=1) else max(f.CLEAN_START, f.CLEAN_END - d)
    n1 = min(n0 + d, f.CLEAN_END)
    a = listed(t0, t1)
    rows = SHOWN[kind]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(rows), 2, figsize=(15, 3.5 * len(rows) + 0.6), sharey="row", squeeze=False)
        for i, what in enumerate(rows):
            _panel(axes[i, 0], what, n0, n1, a.iloc[:0], title=False, numbers=False)
            _panel(axes[i, 1], what, t0, t1, a, title=False)
            axes[i, 0].set_ylabel(YLABEL[what], fontsize=9.5)
            axes[i, 1].set_ylabel("")
            axes[i, 1].set_ylim(axes[i, 0].get_ylim()[0], max(axes[i, 0].get_ylim()[1], axes[i, 1].get_ylim()[1]))
            _time_axis(axes[i, 0], n0, n1, i == len(rows) - 1)
            _time_axis(axes[i, 1], t0, t1, i == len(rows) - 1)
        axes[0, 0].set_title("normal (clean window)", color="#006300")
        here = a[a["kind"].isin([kind])]
        axes[0, 1].set_title(f"{f.CIRCLE[kind]} {f.KINDS[kind]}", color=f.COLOR[kind])
        fig.tight_layout()
        _show(fig)
    for s, e, m in here[["start", "end", "minutes"]].itertuples(index=False):
        print(f"{f.CIRCLE[kind]} from {s:%d.%m.%Y %H:%M:%S} to {e:%H:%M:%S} ({m:.1f} minutes)")
    if here.empty:
        print(f"no anomaly of kind {f.CIRCLE[kind]} in this time frame")


def fig_all_days(START: str, ZOOM: str):
    """Every anomaly as one mark, one row per kind."""
    t0, t1 = window(START, ZOOM)
    a = listed(t0, t1)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(15, 5.2))
        least = (t1 - t0) * 0.0012
        for k, s, e in a[["kind", "start", "end"]].itertuples(index=False):
            mid, half = s + (e - s) / 2, max((e - s) / 2, least)
            ax.barh(9 - k, 2 * half, left=mid - half, height=0.72, color=f.COLOR[k], lw=0)
        _clean_band(ax, t0, t1)
        if t1 > f.CLEAN_END and t0 < pd.Timestamp("2026-11-04 15:45"):
            ax.axvspan(f.CLEAN_END, pd.Timestamp("2026-11-04 15:45"), color=GREY, alpha=0.5, lw=0)
        ax.set_yticks([9 - k for k in f.KINDS], [f"{f.CIRCLE[k]} {f.KINDS[k]}" for k in f.KINDS], fontsize=11)
        for lab, k in zip(ax.get_yticklabels(), f.KINDS):
            lab.set_color(f.COLOR[k])
        n = a["kind"].value_counts()
        for k in f.KINDS:
            ax.text(1.005, 9 - k, f"{n.get(k, 0)}", transform=ax.get_yaxis_transform(), va="center", fontsize=11, color=INK2)
        ax.text(1.005, 8.75, "number", transform=ax.get_yaxis_transform(), va="center", fontsize=10, color=MUTED)
        ax.set_ylim(0.4, 8.95)
        ax.grid(axis="y", visible=False)
        _time_axis(ax, t0, t1)
        ax.set_title("Every anomaly we found (one mark = one anomaly; green = clean window, grey = INVALID rows)", pad=12)
        fig.tight_layout()
        _show(fig)
    print(_count_line(a, t0, t1) + ".")


def fig_cycles():
    """Each row is one 4-hour cycle: the same eight anomalies come in the same order, at the same place."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(15, 7.4), width_ratios=[1, 1])
        for ax, e in zip(axes, (f.E1, f.E2)):
            a = f.anomalies(e)
            a = a[a["start"] < f.CLEAN_START] if e == f.E1 else a
            p, r = f.place(e, a["start"]), f.place(e, a["end"])
            for k, n, x, m in zip(a["kind"], p["cycle"], p["minute"], a["minutes"]):
                if n >= 0:
                    ax.barh(n + 1, max(m, 2.2), left=x, height=0.86, color=f.COLOR[k], lw=0)
            last = int(f.cycles(e)["cycle"].max()) + 1
            for k, m in q.places().items():
                ax.text(m + 4, 0.1, f.CIRCLE[k], ha="center", va="bottom", fontsize=15, color=f.COLOR[k], fontweight="bold")
            ax.set_ylim(last + 0.8, 0.4)
            ax.set_xlim(-6, 242)
            ax.set_xticks(range(0, 241, 30))
            ax.set_xlabel("minutes after the compressed-air anomaly (time of the simulation)")
            ax.set_ylabel("cycle number (one row = one cycle of about 4 hours)" if e == f.E1 else "")
            ax.set_title(f"{f.NAME[e]}: {last} cycles", pad=30)
            ax.grid(axis="y", visible=False)
        fig.tight_layout()
        _legend(fig)
        _show(fig)


def _heat(ax, M, rows, cols, fmt="{:.0f}", vmax=100, row_colors=None):
    ax.imshow(M, cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] == M[i, j]:
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=10.5, color="white" if M[i, j] / vmax > BLUES_TEXT else INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    if row_colors:
        for lab, c in zip(ax.get_yticklabels(), row_colors):
            lab.set_color(c)


def _kind_labels():
    return [f"{f.CIRCLE[k]} {f.KINDS[k]}" for k in f.KINDS]


def fig_per_day():
    """How many anomalies of each kind on every day."""
    a = pd.concat([f.anomalies(e) for e in (f.E1, f.E2)])
    day = a["start"].dt.strftime("%d.%m.")
    day = day.where(~((a["start"] < f.CLEAN_START) & (a["start"] >= pd.Timestamp("2026-11-04"))), "04.11.\n<10:50")
    day = day.where(~((a["start"] >= f.CLEAN_END) & (a["start"] < pd.Timestamp("2026-11-05"))), "04.11.\n>15:00")
    cols = [f"{d:%d.%m.}" for d in pd.date_range("2026-10-29", "2026-11-03")] + ["04.11.\n<10:50", "CLEAN", "04.11.\n>15:00"] \
        + [f"{d:%d.%m.}" for d in pd.date_range("2026-11-05", "2026-11-20")]
    M = pd.crosstab(a["kind"].to_numpy(), day.to_numpy()).reindex(index=list(f.KINDS), columns=cols, fill_value=0).to_numpy(float)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(16, 4.6))
        _heat(ax, M, _kind_labels(), cols, vmax=10, row_colors=[f.COLOR[k] for k in f.KINDS])
        ax.tick_params(axis="x", labelsize=8.5)
        ax.add_patch(plt.Rectangle((6.5, -0.5), 1, 8, fill=False, ec=GREEN, lw=2.5))
        ax.set_title("Number of anomalies per day: every kind on every day, none in the clean window (green frame)", pad=12)
        fig.tight_layout()
        _show(fig)


def fig_ranges():
    """What changes? Normal range (clean window) against the range before 10:50, for every signal we use."""
    w, o = f.table(f.E1), f.signals(f.E1)
    clean = w.index >= f.CLEAN_START
    g = f.group(f.stops(w).query("seconds <= 9")["start"])
    size = pd.Series(g["rows"].to_numpy(float), index=pd.DatetimeIndex(g["start"]))
    items = [(f"Compressed air, machine running\n{f.CA}", o["air running"], 1), (f"Compressed air, machine stopped\n{f.CA}", o["air stopped"], 1),
             (f"Power, machine running\n{f.PW}", o["power running"], 2), (f"Short stops in a row (< 5 min apart)\n{f.SPEED}", size, 3), (f"Fill weight\n{f.FW}", o["weight"], 4),
             (f"Defective bottles per 1,000 (last 60 s)\n{f.DEFECTIVE}", o["defective"], 5), (f"Fill weight, middle value of 3 minutes\n{f.FW}", o["level"], 6),
             (f"Fill weight unchanged for ... seconds\n{f.FW}", o["unchanged s"], 7)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(items), 1, figsize=(15, 8.2))
        for ax, (name, x, k) in zip(axes, items):
            c = x[x.index >= f.CLEAN_START].dropna() if x is size else x[clean].dropna()
            b = x[x.index < f.CLEAN_START].dropna() if x is size else x[~clean].dropna()
            lo, hi = min(b.min(), c.min()), max(b.max(), c.max())
            ax.barh(1, b.max() - b.min(), left=b.min(), height=0.62, color=RED, alpha=0.75)
            ax.barh(0, c.max() - c.min(), left=c.min(), height=0.62, color=GREEN, alpha=0.75)
            pad = (hi - lo) * 0.012
            ax.text(b.max() + pad, 1, f"{b.min():.1f} to {b.max():.1f}", va="center", fontsize=10, color=RED)
            ax.text(c.max() + pad, 0, f"{c.min():.1f} to {c.max():.1f}", va="center", fontsize=10, color="#006300")
            ax.set_xlim(lo - (hi - lo) * 0.03, hi + (hi - lo) * 0.16)
            ax.set_ylim(-0.6, 1.6)
            ax.set_yticks([])
            ax.set_ylabel(f"{f.CIRCLE[k]} " + name, rotation=0, ha="right", va="center", fontsize=10, color=f.COLOR[k])
            ax.tick_params(axis="x", labelsize=8.5)
            ax.spines["left"].set_visible(False)
        axes[0].set_title("Red = 29.10. to 04.11. 10:50 (with anomalies)      Green = 04.11. 10:50-15:00 (clean window)", pad=10, fontsize=12)
        fig.tight_layout(h_pad=0.5)
        _show(fig)


def fig_rare(VARIABLE: str, START: str, ZOOM: str):
    """Rank the values by how often they occur; the rarest are marked red and shown over time."""
    w = f.table(f.E1)
    run = w["machine"] == f.RUNNING
    x = w.loc[run, VARIABLE].dropna().round(1)
    share = x.value_counts(normalize=True)
    rare = share < q.RARE
    flag = x.map(share) < q.RARE
    t0, t1 = window(START, ZOOM, FIRST, f.CLEAN_END)
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.6), width_ratios=[0.85, 1.6])
        a.bar(np.arange(1, len(share) + 1), 100 * share.to_numpy(), width=1, color=np.where(rare, RED, GREY), lw=0)
        a.set_yscale("log")
        a.axhline(100 * q.RARE, color=INK2, lw=0.9)
        a.text(len(share), 100 * q.RARE * 1.2, "1 of 10,000 rows", ha="right", fontsize=9.5, color=INK2)
        a.set_yticks([10, 1, 0.1, 0.01, 0.001], ["10 %", "1 %", "0.1 %", "0.01 %", "0.001 %"])
        a.set_ylim(100 * share.min() * 0.7, 100 * share.max() * 1.6)
        a.set_xlabel("rank of the value (1 = occurs most often)")
        a.set_ylabel("share of all rows (machine running)")
        a.set_title(f"{len(share)} different values, {int(rare.sum())} are rare")
        s = x.loc[t0:t1]
        b.scatter(s.index, s, s=1 if len(s) > 20000 else 5, color=GREY, lw=0, rasterized=True)
        r = flag.loc[t0:t1]
        b.scatter(r.index[r], s[r], s=16, color=RED, lw=0, zorder=3)
        _clean_band(b, t0, t1)
        _time_axis(b, t0, t1)
        b.set_ylabel(f"value of\n{VARIABLE}", fontsize=9.5)
        b.set_title(f"where they lie: {int(r.sum())} rare rows in this time frame")
        fig.tight_layout()
        _show(fig)
    print(f"{VARIABLE}: {int(flag.sum())} rare rows in the whole export of 04.11.2026, {int(flag[flag.index >= f.CLEAN_START].sum())} of them in the clean window (green).")


def fig_costs():
    """Which anomalies cost bottles, and does a failure follow?"""
    r = q.results()["costs"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
        for ax, key, base, title, unit in ((axes[0], "defective per 1,000", "normal, no anomaly", "Defective bottles per 1,000 while it lasts", "defective bottles per 1,000"),
                                           (axes[1], None, "Equipment Failure per hour, all time", "Equipment Failures per hour in the 20 minutes after its start", "Equipment Failures per hour")):
            for j, e in enumerate((f.E1, f.E2)):
                c = r[e]
                y = [c["per kind"][str(k)][key] if key else c["Equipment Failure per hour in the 20 min after the start"][str(k)] for k in f.KINDS]
                ax.bar(np.arange(8) + (j - 0.5) * 0.38, y, width=0.36, color=[f.COLOR[k] for k in f.KINDS], alpha=1 if j == 0 else 0.5)
                for i, v in enumerate(y):
                    ax.text(i + (j - 0.5) * 0.38, v + (3 if key else 0.05), f"{v:.0f}" if key else f"{v:.1f}", ha="center", fontsize=9, color=INK2)
            ax.axhline(r[f.E1][base], color=INK, lw=1.2, ls="--")
            ax.text(9.0, r[f.E1][base] * 1.02, f"{'normal' if key else 'all time'} {r[f.E1][base]:.1f}", fontsize=10, va="bottom", ha="right", color=INK, fontweight="bold")
            ax.set_xticks(range(8), [f.CIRCLE[k] for k in f.KINDS], fontsize=15)
            for lab, k in zip(ax.get_xticklabels(), f.KINDS):
                lab.set_color(f.COLOR[k])
            ax.set_ylabel(unit)
            ax.set_title(title)
            ax.set_xlim(-0.6, 9.1)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylim(0, 260)
        axes[1].set_ylim(0, 4)
        axes[0].text(0.01, 0.97, "dark = export of 04.11., light = export of 20.11.", transform=axes[0].transAxes, fontsize=9.5, color=MUTED, va="top")
        fig.tight_layout()
        _legend(fig)
        _show(fig)


def table_costs() -> pd.DataFrame:
    c = q.results()["costs"][f.E1]
    k = c["per kind"]
    rows = {1: f"about {c['air']['higher %']:.0f} % more compressed air while it lasts", 2: f"about {c['power']['higher %']:.0f} % more power while it lasts",
            3: f"{c['short stops']['stops per anomaly']:.0f} stops of about {c['short stops']['seconds per stop']:.0f} s: {c['short stops']['lost seconds per anomaly']:.0f} s standstill",
            4: "wrong fill weights, but no extra defective bottles", 5: f"about {k['5']['extra defective bottles per anomaly']:.0f} extra defective bottles",
            6: "slightly too much in every bottle, no extra defective bottles", 7: "no real value recorded, no extra defective bottles",
            8: f"about {k['8']['extra defective bottles per anomaly']:.0f} extra defective bottles"}
    t = pd.DataFrame({"anomaly": _kind_labels(), "cost per anomaly (export of 04.11.2026)": [rows[i] for i in f.KINDS],
                      "defective per 1,000": [round(k[str(i)]["defective per 1,000"], 1) for i in f.KINDS]}).set_index("anomaly")
    return t


def fig_rq1():
    r = q.results()["rq1"]
    names = list(r)
    M = np.array([[r[n]["per kind %"][str(k)] for k in f.KINDS] + [r[n]["found %"]] for n in names])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(15, 3.6))
        _heat(ax, M, names, [f.CIRCLE[k] for k in f.KINDS] + ["all"])
        ax.tick_params(axis="x", labelsize=14)
        for lab, k in zip(ax.get_xticklabels(), f.KINDS):
            lab.set_color(f.COLOR[k])
        ax.axvline(7.5, color="white", lw=6)
        for i, n in enumerate(names):
            ax.text(8.85, i, f"{r[n]['false alarms per day']:.0f}", va="center", ha="center", fontsize=11.5, color=RED if r[n]["false alarms per day"] > 1 else INK)
            ax.text(10.05, i, f"{r[n]['warning before the peak (min)']:.1f} min", va="center", ha="center", fontsize=11.5, color=INK)
        ax.text(8.85, -0.72, "false alarms\nper day", ha="center", va="bottom", fontsize=10, color=INK2)
        ax.text(10.05, -0.72, "warning before\nthe peak ① ②", ha="center", va="bottom", fontsize=10, color=INK2)
        ax.set_xlim(-0.5, 10.7)
        ax.set_title("Share of the expected anomalies each method finds (%)", pad=42)
        fig.tight_layout()
        _legend(fig, y=0.0)
        _show(fig)


def fig_rq2():
    r = q.results()["rq2"]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(15, 4.4))
        for j, (key, lab) in enumerate((("batch %", "batch: sees the whole file"), ("online %", "online: sees only the past"))):
            y = [r["per kind"][str(k)][key] for k in f.KINDS] + [r[key]]
            ax.bar(np.arange(9) + (j - 0.5) * 0.4, y, width=0.38, color=GREY if j == 0 else BLUE, label=lab)
            for i, v in enumerate(y):
                ax.text(i + (j - 0.5) * 0.4, v + 1.5, f"{v:.0f}", ha="center", fontsize=10, color=INK2)
        for i, k in enumerate(list(f.KINDS) + ["all"]):
            v = r["later (min)"] if k == "all" else r["per kind"][str(k)]["later (min)"]
            ax.text(i, -23, f"{60 * v:.0f} s later", ha="center", fontsize=10, color=INK2)
        ax.set_xticks(range(9), [f.CIRCLE[k] for k in f.KINDS] + ["all"], fontsize=14)
        for lab, k in zip(ax.get_xticklabels(), f.KINDS):
            lab.set_color(f.COLOR[k])
        ax.set_ylim(0, 118)
        ax.set_ylabel("found (% of the expected anomalies)")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Batch against online: {r['batch %']:.0f} % against {r['online %']:.0f} % found, online about {60 * r['later (min)']:.0f} s later")
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=10.5)
        fig.tight_layout()
        _legend(fig)
        _show(fig)


def fig_rq3_sampling():
    r = q.results()["rq3 sampling"]
    M = np.array([[x["per kind %"][str(k)] for x in r] for k in f.KINDS] + [[x["all %"] for x in r]])
    e2 = q.results()[f"list {f.E2}"]
    extra = np.array([[e2["found per kind %"][str(k)]] for k in f.KINDS] + [[100 * e2["found at their time"] / e2["planned"]]])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(13, 4.8))
        _heat(ax, np.hstack([M, np.full((9, 1), np.nan), extra]), _kind_labels() + ["all"], [f"{x['interval s']} s" for x in r] + ["", "real 10 s\n(20.11.)"], row_colors=[f.COLOR[k] for k in f.KINDS] + [INK])
        ax.set_xlabel("sampling interval of the archive (3 s = as recorded; coarser = only every 2nd, 3rd ... row kept)")
        ax.set_title("Anomalies still found (%) when the archive records less often")
        fig.tight_layout()
        _show(fig)


def fig_rq3_hysteresis():
    r = q.results()["rq3 hysteresis"]
    cols = [f"{x['hysteresis']:g}" for x in r]
    ks = [1, 2, 4, 6, 7, 8]
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.0), width_ratios=[1.15, 1])
        _heat(a, np.array([[x["per kind %"][str(k)] for x in r] for k in ks]), [f"{f.CIRCLE[k]} {f.KINDS[k]}" for k in ks], cols, row_colors=[f.COLOR[k] for k in ks])
        a.set_title("Anomalies still found (%)")
        a.set_xlabel("hysteresis (a row is stored only if the value changes by more)")
        _heat(b, np.array([[x["rows stored %"][v] for x in r] for v in (f.CA, f.PW, f.FW)]), [f.CA, f.PW, f.FW], cols)
        b.tick_params(axis="y", labelsize=9.5)
        b.set_title("Rows stored (% of recording every 3 s)")
        b.set_xlabel("hysteresis")
        fig.tight_layout()
        _show(fig)


def fig_forecast(START: str, ZOOM: str):
    """Predicted and real starts, and the forecast for the 12 hours after the end of the data."""
    end = LAST
    t0, t1 = window(START, ZOOM, pd.Timestamp("2026-11-02"), end + pd.Timedelta(hours=12))
    rule = q.forecast_rule()
    band = pd.Timedelta(minutes=15)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(15, 5.0))
        for e in (f.E1, f.E2):
            a = f.anomalies(e)
            bpm = f.bottle_rate(e, center=False)
            last = f.CLEAN_START if e == f.E1 else end
            first = pd.Timestamp("2026-11-01 20:00") if e == f.E1 else f.table(e).index.min()
            for x in [z for z in q.anchors(e, first, last) if z >= t0 - pd.Timedelta(hours=5)]:
                for k, m in rule.items():
                    p = x + pd.Timedelta(seconds=round(60 * m * 990 / bpm.asof(x)))
                    if t0 <= p <= min(t1, end):
                        real = a.loc[[q.same_kind(k, z) for z in a["kind"]], "start"]
                        ok = len(real) and np.abs((pd.DatetimeIndex(real) - p).total_seconds()).min() <= 900
                        ax.barh(9 - k, 2 * band, left=p - band, height=0.7, color=GREEN if ok else RED, alpha=0.35, lw=0)
            for k, s in a[["kind", "start"]].itertuples(index=False):
                if t0 <= s <= t1:
                    ax.vlines(s, 9 - k - 0.4, 9 - k + 0.4, color=INK, lw=1.7)
        nx = q.forecast_next(12)
        for t, k in nx[["time", "kind"]].itertuples(index=False):
            if t0 <= t <= t1:
                ax.barh(9 - k, 2 * band, left=t - band, height=0.7, color=BLUE, alpha=0.4, lw=0)
        _clean_band(ax, t0, t1)
        if t0 < end < t1:
            ax.axvline(end, color=INK2, lw=1, ls="--")
            ax.text(end, 8.66, " end of the data", fontsize=10, color=INK2, va="center")
        ax.set_yticks([9 - k for k in f.KINDS], _kind_labels())
        for lab, k in zip(ax.get_yticklabels(), f.KINDS):
            lab.set_color(f.COLOR[k])
        ax.set_ylim(0.4, 8.95)
        ax.grid(axis="y", visible=False)
        _time_axis(ax, t0, t1)
        ax.set_title("Forecast and reality", pad=34)
        ax.legend(handles=[Patch(color=GREEN, alpha=0.35, label="predicted (± 15 min), came true"), Patch(color=RED, alpha=0.35, label="predicted, not seen in the data"),
                           Patch(color=BLUE, alpha=0.4, label="forecast, cannot be checked yet"), Line2D([], [], color=INK, lw=1.7, label="real start")],
                  loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=4, fontsize=10)
        fig.tight_layout()
        _show(fig)


def table_forecast() -> pd.DataFrame:
    t = pd.DataFrame(q.results()["forecast test"])
    rows = []
    for k in f.KINDS:
        m = q.forecast_rule()[k]
        row = {"anomaly": f"{f.CIRCLE[k]} {f.KINDS[k]}", "starts after ① (minutes)": m if k != 1 else "240 (the next one)"}
        for name in t["tested on"].unique():
            x = t[(t["tested on"] == name) & (t["kind"] == k)].iloc[0]
            row[f"{name}: right"] = f"{x['right']:.0f} of {x['predictions']:.0f} ({100 * x['right'] / x['predictions']:.0f} %, by chance {x['by chance %']:.0f} %)"
        rows.append(row)
    return pd.DataFrame(rows).set_index("anomaly")


def table_next() -> pd.DataFrame:
    n = q.forecast_next(12)
    return pd.DataFrame({"expected start (± 15 min)": n["time"].dt.strftime("%d.%m.%Y %H:%M"), "anomaly": [f"{f.CIRCLE[k]} {f.KINDS[k]}" for k in n["kind"]]})


def fig_before():
    """Is there a sign in the values before an anomaly starts?  Average course around the moment we mark it."""
    w, o, a = f.table(f.E1), f.signals(f.E1), f.anomalies(f.E1)
    run = w["machine"] == f.RUNNING
    near = pd.Series(False, index=w.index)
    for s, e in zip(a["start"], a["end"]):
        near.loc[s - pd.Timedelta(minutes=10):e + pd.Timedelta(minutes=5)] = True
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(15, 4.6))
        for k, v in ((1, f.CA), (2, f.PW), (4, f.FW)):
            x = (w[v] - 500).abs() if k == 4 else w[v]
            x, normal = x[run], x[run & ~near]
            parts = []
            for t in a.loc[a["kind"] == k, "start"]:
                s = x.loc[t - pd.Timedelta(minutes=25):t + pd.Timedelta(minutes=10)]
                parts.append(pd.DataFrame({"m": np.floor((s.index - t).total_seconds() / 60).astype(int), "x": s.to_numpy()}))
            c = ((pd.concat(parts).groupby("m")["x"].mean() - normal.mean()) / normal.std()).loc[-25:9]
            ax.plot(c.index + 0.5, c, color=f.COLOR[k], lw=2.2, marker="o", ms=4, label=f"{f.CIRCLE[k]} {f.KINDS[k]}")
        ax.axvline(0, color=INK2, lw=1, ls="--")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.text(0.15, ax.get_ylim()[1] * 0.96, "we mark it here", fontsize=10, color=INK2, va="top")
        ax.set_xlabel("minutes before (-) and after (+) the moment we mark the anomaly; one point = average of one minute over all anomalies")
        ax.set_ylabel("average deviation from normal\n(in standard deviations)")
        ax.set_title("Until about 5 minutes before, the values look completely normal")
        ax.legend(loc="upper left", fontsize=10.5)
        fig.tight_layout()
        _show(fig)


def fig_data():
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(15, 2.6))
        ax.barh(1, f.CLEAN_START - FIRST, left=FIRST, height=0.5, color=RED, alpha=0.55)
        ax.barh(1, f.CLEAN_END - f.CLEAN_START, left=f.CLEAN_START, height=0.5, color=GREEN, alpha=0.8)
        ax.barh(0, LAST - f.CLEAN_END, left=f.CLEAN_END, height=0.5, color=BLUE, alpha=0.55)
        ax.text(FIRST + (f.CLEAN_START - FIRST) / 2, 1, "one row every 3 s, with anomalies", ha="center", va="center", fontsize=10.5, color=INK)
        ax.annotate("clean window\n04.11. 10:50-15:00", (f.CLEAN_END, 1), xytext=(10, 0), textcoords="offset points", fontsize=10, color="#006300", va="center")
        ax.text(f.CLEAN_END + (LAST - f.CLEAN_END) / 2, 0, "one row every 10 s, no label from COPA-DATA", ha="center", va="center", fontsize=10.5, color=INK)
        ax.set_yticks([1, 0], [f.NAME[f.E1], f.NAME[f.E2]], fontsize=11)
        ax.set_ylim(-0.6, 1.6)
        ax.grid(axis="y", visible=False)
        _time_axis(ax, FIRST - pd.Timedelta(hours=6), LAST + pd.Timedelta(hours=6))
        ax.set_title("The data: two exports, one after the other")
        fig.tight_layout()
        _show(fig)


def table_rules() -> pd.DataFrame:
    """The rule behind every kind, with the numbers from the clean window (export of 04.11.2026, one row every 3 s)."""
    l = {k: v for k, v in f.limits(f.E1).items()}
    r = {1: f"value above {l['air running'][1]:.1f} (running) or {l['air stopped'][1]:.1f} (stopped), or 60 s average above {l['air 60 s average'][1]:.1f}",
         2: f"value above {l['power running'][1]:.1f} (running), or 60 s average above {l['power 60 s average'][1]:.1f}",
         3: "at least 5 stops shorter than 10 s, less than 5 minutes apart (clean window: at most 4)",
         4: f"value below {l['weight'][0]:.1f} or above {l['weight'][1]:.1f}, or 60 s spread (standard deviation) above {l['spread'][1]:.2f}",
         5: f"more than {l['defective'][1]:.0f} defective bottles per 1,000 in the last 60 s",
         6: f"middle value (median) of the last 3 minutes above {l['level'][1]:.1f} (or below {l['level'][0]:.1f})",
         7: "the same value for at least 30 s while the machine runs (clean window: at most 6 s)",
         8: "the rules of 4 and 5 at the same time"}
    return pd.DataFrame({"anomaly": _kind_labels(), "variable": [f.VARIABLE[k] for k in f.KINDS], "marked when": [r[k] for k in f.KINDS]}).set_index("anomaly")


def table_list() -> pd.DataFrame:
    r = q.results()
    a, b = r[f"list {f.E1}"], r[f"list {f.E2}"]
    t = pd.DataFrame({"anomaly": _kind_labels(), "found 29.10.-04.11. 10:50": [a["per kind"][str(k)] for k in f.KINDS], "in the clean window": 0,
                      "found 04.11.-20.11.": [b["per kind"][str(k)] for k in f.KINDS], "typical length (minutes)": [round(a["median minutes"][str(k)], 1) for k in f.KINDS],
                      "starts ... minutes after \u2460": [q.places()[k] for k in f.KINDS]}).set_index("anomaly")
    t.loc["all"] = [a["anomalies"], a["in the clean window"], b["anomalies"], "", ""]
    return t


def example_rows(variable: str = f.CA):
    return f.table(f.E1).loc["2026-10-30 20:14:00":"2026-10-30 20:14:15"].iloc[:, :18]


def fig_nth(KIND: str, NUMBER: int, ZOOM: str = "25 minutes"):
    """Pick one anomaly: kind and number (1 = the first one of that kind)."""
    k = int(re.search(r"\d", str(KIND)).group()) if re.search(r"\d", str(KIND)) else [i for i in f.KINDS if f.CIRCLE[i] in str(KIND)][0]
    a = listed(FIRST, LAST)
    a = a[a["kind"] == k].reset_index(drop=True)
    n = min(max(int(NUMBER), 1), len(a))
    s, e = a.loc[n - 1, ["start", "end"]]
    d = span(ZOOM) or pd.Timedelta(minutes=25)
    print(f"number {n} of {len(a)}")
    fig_kind(k, (s - (d - (e - s)) / 2).strftime("%Y-%m-%d %H:%M:%S"), ZOOM)


def table(df: pd.DataFrame) -> None:
    """Show a table with left-aligned text (also in the dark theme)."""
    from IPython.display import HTML, display
    html = df.to_html(border=0).replace("<th>", '<th style="text-align:left;padding:4px 12px 4px 0">').replace("<td>", '<td style="text-align:left;padding:4px 12px 4px 0">')
    html = html.replace('<tr style="text-align: right;">', '<tr style="text-align:left">')
    display(HTML(f'<div style="font-size:14px">{html}</div>'))
