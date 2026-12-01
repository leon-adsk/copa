"""
findings.py - everything the notebook shows: data, the eight kinds of anomalies, and the limits behind them.

Data:  data/m7_exports.npz = the six zenon exports of filler M7, value by value (made and checked by build_data.py).
Label: COPA-DATA, mail 13.11.2026: anomalies until 04.11.2026 ~10:50, none 10:50-15:00 ("clean window").

Method in one sentence: what never happens in the clean window is an anomaly.
    * limits      = lowest and highest value in the clean window, widened by one standard deviation
    * one anomaly = marked rows of the same signal less than 5 minutes apart, together at least 1 minute long
All column names are the real zenon names; derived columns are named after the variable they come from.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
VERSION = (HERE / "VERSION").read_text().strip()

# ------------------------------------------------------------------ real zenon names
CA, PW, FW = "Sim/Global/M7_CompAir", "Sim/Global/M7_Power", "Sim/Global/M7_FillWeight"
SPEED, TARGET = "Sim/Global/M7.Status.CurMachSpeed", "Sim/Global/M7.Status.MachSpeed"
FILLED, DEFECTIVE = "Sim/Global/M7.Admin.ProductData_ProcessedCount", "Sim/Global/M7.Admin.ProductData_DefectiveCount"
STATE = "M07.WS_Cur_State"

E1, E2 = "export_2026-11-04", "export_2026-11-20"
NAME = {E1: "export of 04.11.2026", E2: "export of 20.11.2026"}
STEP = {E1: 3, E2: 10}                                  # seconds between two rows
CLEAN_START, CLEAN_END = pd.Timestamp("2026-11-04 10:50"), pd.Timestamp("2026-11-04 15:00")
RUNNING, STOPPED = "running", "stopped"

# ------------------------------------------------------------------ the eight kinds of anomalies, in the order they come
KINDS = {1: "Compressed air rises", 2: "Power rises", 3: "Many short stops", 4: "Fill weight jumps",
         5: "Many defective bottles", 6: "Fill weight slightly too high", 7: "Fill weight frozen",
         8: "Many defective bottles and fill weight jumps"}
VARIABLE = {1: CA, 2: PW, 3: SPEED, 4: FW, 5: DEFECTIVE, 6: FW, 7: FW, 8: f"{DEFECTIVE} and {FW}"}
COLOR = {1: "#2a78d6", 2: "#eb6834", 3: "#6250d6", 4: "#1baf7a", 5: "#d03b3b", 6: "#b88700", 7: "#0f8b8d", 8: "#a3346b"}
CIRCLE = {k: chr(0x2460 + k - 1) for k in KINDS}

# ------------------------------------------------------------------ rules (chosen on the clean window, see README)
GAP_S, MIN_S = 300, 60                                  # rows of one signal < 5 min apart = one anomaly; at least 1 minute long
SHORT_STOP_S = {E1: 9, E2: 12}                          # a "short stop": shorter than 10 s (one row at 10 s sampling)
SHORT_STOPS = 5                                         # at least 5 short stops, < 5 min apart (clean window: at most 4)
FROZEN_S = {E1: 30, E2: 60}                             # fill weight unchanged while running (clean window: at most 6 s, at 9 s sampling 18 s)
UPPER_ONLY = {"spread", "defective"}

MISSING = np.iinfo(np.int32).min


# =============================================================================== data
@lru_cache(maxsize=1)
def _npz():
    return np.load(REPO / "data" / "m7_exports.npz")


@lru_cache(maxsize=None)
def table(export: str) -> pd.DataFrame:
    """One row per timestamp, one column per variable (real names), INVALID rows left out (empty)."""
    z = _npz()
    t = pd.DatetimeIndex(z[f"{export}|time"].astype("datetime64[ms]"), name="timestamp")
    head = f"{export}|cyclic|"
    cols = {}
    for k in z.files:
        if k.startswith(head):
            x = z[k]
            cols[k[len(head):]] = np.where(x == MISSING, np.nan, x / 10)
    w = pd.DataFrame(cols, index=t)
    for v in ("M07.WS_Cur_State", "M07.WS_Cur_Prog", "M07.WS_Cur_Mode"):      # archive 07: last value carried forward
        c = changes(export, v)
        w[v] = c.reindex(t, method="ffill").to_numpy()
    sp = w[SPEED]
    w["machine"] = np.select([sp.isna(), (sp == 1100) & (w[TARGET] == 550), sp == 0, sp.isin([990, 1089])],
                             ["no value", "order end", STOPPED, RUNNING], default="other")
    return w


@lru_cache(maxsize=None)
def changes(export: str, variable: str) -> pd.Series:
    """Archive 07 (recorded on change): every recorded value with its time."""
    z = _npz()
    t = pd.DatetimeIndex(z[f"{export}|change|{variable}|time"].astype("datetime64[ms]"))
    s = pd.Series(z[f"{export}|change|{variable}|value"].astype(float), index=t)
    return s[~s.index.duplicated(keep="last")]


def files() -> pd.DataFrame:
    z = _npz()
    rows = [[NAME[e], *r] for e in (E1, E2) for r in z[f"{e}|files"].tolist()]
    return pd.DataFrame(rows, columns=["export", "file", "recorded", "rows", "INVALID rows", "first", "last"])


def first_rows(export: str = E1) -> list[str]:
    return _npz()[f"{export}|first rows"].tolist()


# =============================================================================== signals (derived from real values only)
def _seconds(ix: pd.DatetimeIndex) -> np.ndarray:
    return ix.astype("datetime64[ms]").astype(np.int64).to_numpy() / 1000


def _unchanged(x: np.ndarray, t: np.ndarray, run: np.ndarray) -> np.ndarray:
    """Seconds since the value last changed, while the machine runs."""
    ok = run & ~np.isnan(x)
    new = np.ones(len(x), bool)
    new[1:] = ~(ok[1:] & ok[:-1] & (x[1:] == x[:-1]))
    start = np.where(new, np.arange(len(x)), 0)
    start = np.maximum.accumulate(start)
    return np.where(ok, t - t[start], np.nan)


def derive(w: pd.DataFrame, step: float, frozen_s: float, center: bool = False) -> pd.DataFrame:
    """The signals that are compared with the clean window. center=False uses past rows only (as it would live)."""
    run, stop = w["machine"] == RUNNING, w["machine"] == STOPPED
    seg = (w["machine"] != w["machine"].shift()).cumsum()
    t = _seconds(w.index)

    def roll(x, seconds, how, share=0.5):
        r = x.groupby(seg).rolling(f"{seconds}s", center=center, min_periods=max(3, int(round(share * seconds / step))))
        return getattr(r, how)().reset_index(level=0, drop=True).reindex(w.index).where(run)

    o = pd.DataFrame(index=w.index)
    o["air running"], o["air stopped"] = w[CA].where(run), w[CA].where(stop)
    o["air 60 s average"] = roll(w[CA].where(run), 60, "mean")
    o["power running"], o["power stopped"] = w[PW].where(run), w[PW].where(stop)
    o["power 60 s average"] = roll(w[PW].where(run), 60, "mean")
    o["weight"] = w[FW].where(run)
    o["spread"] = roll(w[FW].where(run), 60, "std")
    o["unchanged s"] = _unchanged(w[FW].to_numpy(), t, run.to_numpy())
    o["level"] = (w[FW].where(run & ~(o["unchanged s"] >= frozen_s)).rolling("180s", center=center, min_periods=max(5, int(90 / step)))
                  .median().where(run))
    d, p = w[DEFECTIVE].diff(), w[FILLED].diff()
    ok = run & (d >= 0) & (p >= 0)                      # bottles since the previous row; a new order (counters back to 0) is skipped
    bad, all_ = d.where(ok, 0).fillna(0).rolling("60s", center=center).sum(), p.where(ok, 0).fillna(0).rolling("60s", center=center).sum()
    o["defective"] = (1000 * bad / all_).where((all_ > 400) & run)            # per 1,000 bottles of the last 60 s
    o["bottles"], o["bad bottles"] = p.where(ok, 0).fillna(0), d.where(ok, 0).fillna(0)
    return o


SIGNAL = {"air": ["air running", "air stopped", "air 60 s average"], "power": ["power running", "power stopped", "power 60 s average"],
          "jumps": ["weight", "spread"], "level": ["level"], "defects": ["defective"]}


@lru_cache(maxsize=None)
def signals(export: str, center: bool = False) -> pd.DataFrame:
    return derive(table(export), STEP[export], FROZEN_S[export], center)


def fit_limits(o: pd.DataFrame, rows) -> dict:
    """(low, high) per signal: lowest and highest value in `rows`, widened by one standard deviation."""
    return {c: (o.loc[rows, c].min() - o.loc[rows, c].std(), o.loc[rows, c].max() + o.loc[rows, c].std())
            for cols in SIGNAL.values() for c in cols}


@lru_cache(maxsize=None)
def limits(export: str, center: bool = False) -> dict:
    w1 = table(E1)
    lim = fit_limits(signals(E1, center), w1.index >= CLEAN_START)
    if export == E1:
        return lim
    thin = w1.iloc[::3]                                 # the 10 s export is compared with the clean window thinned to 9 s
    lt = fit_limits(derive(thin, 9, FROZEN_S[E2], center), thin.index >= CLEAN_START)
    single = ("air running", "air stopped", "power running", "power stopped", "weight")
    return {c: (lim[c] if c in single else lt[c]) for c in lim}


def marks(o: pd.DataFrame, lim: dict) -> pd.DataFrame:
    """True where a signal is outside its limits."""
    return pd.DataFrame({c: (o[c] > hi) | ((o[c] < lo) if c not in UPPER_ONLY else False) for c, (lo, hi) in lim.items()})


# =============================================================================== anomalies
def group(times, gap: float = GAP_S) -> pd.DataFrame:
    """Marked rows less than `gap` seconds apart belong together."""
    t = pd.Series(pd.DatetimeIndex(times))
    if not len(t):
        return pd.DataFrame({"start": pd.DatetimeIndex([]), "end": pd.DatetimeIndex([]), "rows": []})
    g = (t.diff().dt.total_seconds() > gap).cumsum()
    return t.groupby(g.to_numpy()).agg(start="min", end="max", rows="size").reset_index(drop=True)


def stops(w: pd.DataFrame) -> pd.DataFrame:
    """Every stop: CurMachSpeed goes to 0; how long until it runs again."""
    sp = w[SPEED]
    s, go = w.index[(sp == 0) & (sp.shift() > 0)], w.index[(sp > 0) & (sp.shift() == 0)]
    k = np.searchsorted(go.to_numpy(), s.to_numpy(), side="right")
    sec = np.array([(go[i] - x).total_seconds() if i < len(go) else np.nan for i, x in zip(k, s)])
    return pd.DataFrame({"start": s, "seconds": sec})


def _touch(a: pd.DataFrame, b: pd.DataFrame, slack_s: float = 120) -> np.ndarray:
    """For every row of a: does an event of b overlap it (or lie less than slack_s away)?"""
    s = pd.Timedelta(seconds=slack_s)
    return np.array([((b["start"] <= e + s) & (b["end"] >= x - s)).any() for x, e in zip(a["start"], a["end"])], bool)


def find(w: pd.DataFrame, o: pd.DataFrame, lim: dict, step: float, short_s: float, frozen_s: float,
         short_stops: int = SHORT_STOPS) -> pd.DataFrame:
    """All anomalies of one export: kind (1-8), start, end."""
    m = marks(o, lim)
    ev = {s: group(w.index[m[c].any(axis=1).to_numpy()]) for s, c in SIGNAL.items()}
    loose = ev["jumps"]
    ev = {s: g[(g["end"] - g["start"]).dt.total_seconds() >= MIN_S].reset_index(drop=True) for s, g in ev.items()}
    st = stops(w)
    g3 = group(st.loc[st["seconds"] <= short_s, "start"])
    g3 = g3[g3["rows"] >= short_stops]
    g7 = group(w.index[(o["unchanged s"] >= frozen_s).to_numpy()])
    out = [ev["air"].assign(kind=1), ev["power"].assign(kind=2), g3.assign(kind=3), g7.assign(kind=7)]
    d, j, l = ev["defects"], ev["jumps"], ev["level"]
    both = np.zeros(len(d), bool)                       # defective bottles together with jumping fill weight?
    jump_rows = m[SIGNAL["jumps"]].any(axis=1)
    for i, (a, b) in enumerate(zip(d["start"], d["end"])):
        both[i] = int(jump_rows.loc[a - pd.Timedelta(seconds=60):b].sum()) * step >= 12
    d = d.assign(kind=np.where(both, 8, 5))
    d8 = d[d["kind"] == 8]
    if len(d8):                                         # the jumps belong to the same anomaly: take the full time span
        new = []
        for a, b in zip(d8["start"], d8["end"]):
            near = loose[(loose["start"] <= b + pd.Timedelta(minutes=2)) & (loose["end"] >= a - pd.Timedelta(minutes=2))]
            new.append((min([a, *near["start"]]), max([b, *near["end"]])))
        d.loc[d8.index, "start"], d.loc[d8.index, "end"] = [x for x, _ in new], [y for _, y in new]
    out.append(d)
    out.append(j[~_touch(j, d)].assign(kind=4))
    used = pd.concat([d, j, g7])
    out.append(l[~_touch(l, used)].assign(kind=6))
    r = pd.concat(out)[["kind", "start", "end"]].sort_values(["start", "kind"]).reset_index(drop=True)
    r["minutes"] = (r["end"] - r["start"]).dt.total_seconds() / 60
    return r


@lru_cache(maxsize=None)
def anomalies(export: str, center: bool = False) -> pd.DataFrame:
    """The list of all anomalies of one export."""
    return find(table(export), signals(export, center), limits(export, center), STEP[export], SHORT_STOP_S[export], FROZEN_S[export])


# =============================================================================== the clock of the simulation
@lru_cache(maxsize=None)
def bottle_rate(export: str, center: bool = True) -> pd.Series:
    """Bottles per minute while CurMachSpeed = 990 (average over one hour)."""
    w, step = table(export), STEP[export]
    more, sec = w[FILLED].diff(), w.index.to_series().diff().dt.total_seconds()
    ok = (w[SPEED] == 990) & (w[SPEED].shift() == 990) & (more >= 0) & (sec <= 3 * step)
    b, s = more.where(ok, 0).fillna(0).rolling("60min", center=center).sum(), sec.where(ok, 0).fillna(0).rolling("60min", center=center).sum()
    r = (60 * b / s).where(s > 300)
    return r.ffill().bfill() if center else r.ffill()


@lru_cache(maxsize=None)
def clock(export: str) -> pd.Series:
    """Minutes of simulation time: real minutes, slowed down by 905/990 where only about 905 bottles per minute are filled."""
    w = table(export)
    sec = w.index.to_series().diff().dt.total_seconds().fillna(0).clip(upper=3600)
    return pd.Series(np.cumsum(sec / 60 * np.where(bottle_rate(export) > 948, 1.0, 905 / 990)), index=w.index)


CYCLE = 240                                             # minutes of simulation time


@lru_cache(maxsize=None)
def cycles(export: str) -> pd.DataFrame:
    """Start of every cycle = start of a compressed-air anomaly of at least 2 minutes; number of the cycle."""
    a = anomalies(export)
    a = a[(a["kind"] == 1) & (a["minutes"] >= 2)]
    c = np.array([clock(export).asof(t) for t in a["start"]])
    k = np.round((c - c[0]) / CYCLE).astype(int)
    return pd.DataFrame({"start": a["start"].to_numpy(), "clock": c, "cycle": k, "drift": c - c[0] - CYCLE * k})


def place(export: str, times) -> pd.DataFrame:
    """Cycle number and minute inside the cycle (simulation time) for any times."""
    cy, clk = cycles(export), clock(export)
    c = np.array([clk.asof(pd.Timestamp(t)) for t in times], float)
    p = c - cy["clock"].iloc[0] - np.interp(c, cy["clock"], cy["drift"])
    n = np.floor((p + 8) / CYCLE).astype(int)
    return pd.DataFrame({"cycle": n, "minute": p - n * CYCLE})
