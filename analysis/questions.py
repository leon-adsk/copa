"""
questions.py - the research questions, the costs and the forecast, all on the corrected list of eight kinds of anomalies.

Reference: the timetable of the simulation. Every cycle (240 minutes of simulation time, it starts with the compressed-air
anomaly) should contain each of the eight kinds once, at its place. The places are learned on 29.10.-01.11. only.
Run from the repo root to recompute results/results.json:   uv run python analysis/questions.py
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import findings as f  # noqa: E402

LEARN_UNTIL = pd.Timestamp("2026-11-02")
BEFORE, AFTER = 4, 14                                   # a planned anomaly counts as found if marked from 4 min before to 14 min after
RARE = 1e-4                                             # rare value: seen in fewer than 1 of 10,000 rows


# =============================================================================== the timetable
@lru_cache(maxsize=1)
def places() -> dict:
    """Minute inside the cycle at which each kind starts, learned on 29.10.-01.11.2026."""
    a = f.anomalies(f.E1)
    a = a[a["start"] < LEARN_UNTIL].reset_index(drop=True)
    a = pd.concat([a, f.place(f.E1, a["start"])], axis=1)
    a = a[a["cycle"] >= 0]
    return {k: round(float(a.loc[a["kind"] == k, "minute"].median())) for k in f.KINDS}


def _real_time(export: str, minutes) -> pd.DatetimeIndex:
    clk = f.clock(export)
    t = np.interp(np.asarray(minutes, float), clk.to_numpy(), f._seconds(clk.index), left=np.nan, right=np.nan)
    return pd.to_datetime(np.round(t), unit="s")


@lru_cache(maxsize=None)
def expected(export: str) -> pd.DataFrame:
    """When each kind should start in every cycle (real time)."""
    cy = f.cycles(export)
    base = cy["clock"].iloc[0]
    rows = []
    for n in range(int(cy["cycle"].max()) + 1):
        for k, m in places().items():
            c = base + n * f.CYCLE + m
            rows.append((n, k, c + np.interp(c, cy["clock"], cy["drift"])))
    e = pd.DataFrame(rows, columns=["cycle", "kind", "clock"])
    e["time"] = _real_time(export, e["clock"])
    e = e.dropna(subset=["time"])
    if export == f.E1:
        e = e[e["time"] < f.CLEAN_START - pd.Timedelta(minutes=5)]
    else:                                               # last cycle: only what lies inside the data
        e = e[e["time"] < f.table(export).index.max() - pd.Timedelta(minutes=AFTER)]
    return e.reset_index(drop=True)


def same_kind(planned: int, found: int) -> bool:        # 5 and 8 are told apart by the jumps, which can be too weak to see
    return planned == found or {planned, found} == {5, 8}


def found_by_list(export: str, a: pd.DataFrame, e: pd.DataFrame | None = None) -> pd.DataFrame:
    """For every planned anomaly: was one of that kind found at its time? When did it start?"""
    e = expected(export) if e is None else e
    ok, when = [], []
    for t, k in zip(e["time"], e["kind"]):
        x = a[(a["start"] <= t + pd.Timedelta(minutes=AFTER)) & (a["end"] >= t - pd.Timedelta(minutes=BEFORE))]
        x = x[[same_kind(k, q) for q in x["kind"]]]
        ok.append(len(x) > 0)
        when.append(x["start"].iloc[0] if len(x) else pd.NaT)
    return e.assign(found=ok, start=pd.DatetimeIndex(when))


def found_by_rows(export: str, flag: pd.Series) -> pd.DataFrame:
    """For every planned anomaly: is any row marked at its time?  And between two anomalies, where nothing is planned?"""
    e = expected(export)
    t = f._seconds(flag.index[flag.to_numpy(bool)])
    def hit(a, b):
        return np.searchsorted(t, f._seconds(b), side="right") > np.searchsorted(t, f._seconds(a), side="left")
    T = pd.DatetimeIndex(e["time"])
    first = np.searchsorted(t, f._seconds(T - pd.Timedelta(minutes=BEFORE)), side="left")
    out = e.assign(found=hit(T - pd.Timedelta(minutes=BEFORE), T + pd.Timedelta(minutes=AFTER)),
                   gap=hit(T + pd.Timedelta(minutes=17), T + pd.Timedelta(minutes=25)))
    tt = np.append(t, np.nan)[np.minimum(first, len(t))]
    out["first alarm"] = pd.to_datetime(np.where(out["found"], tt, np.nan), unit="s")
    return out


# =============================================================================== methods (research question 1)
def rare_rows(export: str) -> pd.Series:
    """Rank the values of each variable by how often they occur; mark values seen in fewer than 1 of 10,000 rows."""
    w = f.table(export)
    flag = pd.Series(False, index=w.index)
    for cond, vs in ((f.RUNNING, (f.FW, f.CA, f.PW)), (f.STOPPED, (f.CA, f.PW))):
        m = w["machine"] == cond
        for v in vs:
            x = w.loc[m, v].round(1)
            share = x.map(x.value_counts(normalize=True))
            flag.loc[x.index[(share < RARE).to_numpy()]] = True
    return flag


def range_rows(export: str, center: bool = False) -> pd.Series:
    """Rows inside the anomalies of our list (outside the clean-window range)."""
    ix = f.table(export).index
    flag = pd.Series(False, index=ix)
    for a, b in zip(f.anomalies(export, center)["start"], f.anomalies(export, center)["end"]):
        flag.loc[a:b] = True
    return flag


@lru_cache(maxsize=None)
def features(export: str) -> pd.DataFrame:
    w, o = f.table(export), f.signals(export)
    st = f.stops(w)
    n = pd.Series(1.0, index=pd.DatetimeIndex(st["start"])).groupby(level=0).sum().reindex(w.index, fill_value=0).rolling("10min").sum()
    x = o[["air running", "air 60 s average", "power running", "power 60 s average", "weight", "spread", "level", "unchanged s", "defective"]].copy()
    x["stops in 10 min"] = n
    return x


def forest_rows(export: str, budget: float) -> pd.Series:
    """Isolation Forest on the same signals; it marks the `budget` share of rows that look most unusual."""
    from sklearn.ensemble import IsolationForest
    x = features(export).dropna()
    iso = IsolationForest(n_estimators=200, contamination=budget, random_state=0).fit(x.to_numpy())
    flag = pd.Series(False, index=f.table(export).index)
    flag.loc[x.index] = iso.predict(x.to_numpy()) == -1
    return flag


def clean_alarms(flag: pd.Series) -> int:
    t = flag.index[flag.to_numpy(bool)]
    return len(f.group(t[t >= f.CLEAN_START], 120))


def half_half(center: bool = False) -> int:
    """Fair false-alarm test of our limits: limits from one half of the clean window, anomalies counted in the other half."""
    w, o = f.table(f.E1), f.signals(f.E1, center)
    mid = f.CLEAN_START + (f.CLEAN_END - f.CLEAN_START) / 2
    ix = w.index
    n = 0
    for tr, te in (((ix >= f.CLEAN_START) & (ix < mid), ix >= mid), (ix >= mid, (ix >= f.CLEAN_START) & (ix < mid))):
        a = f.find(w[te], o[te], f.fit_limits(o, tr), 3, f.SHORT_STOP_S[f.E1], f.FROZEN_S[f.E1])
        n += len(a)
    return n


def peak_times(export: str) -> pd.DataFrame:
    """Compressed air and power: the moment of the highest 60 s average (or highest value) inside the anomaly."""
    w, o = f.table(export), f.signals(export)
    rows = []
    for k, v in ((1, f.CA), (2, f.PW)):
        a = f.anomalies(export)
        for s, e in a.loc[a["kind"] == k, ["start", "end"]].itertuples(index=False):
            x = w.loc[s:e, v]
            rows.append((k, s, e, x.idxmax()))
    return pd.DataFrame(rows, columns=["kind", "start", "end", "peak"])


def rq1() -> dict:
    flags = {"Rare values": rare_rows(f.E1), "Outside the normal range": range_rows(f.E1),
             "Isolation Forest (1 % of rows)": forest_rows(f.E1, 0.01), "Isolation Forest (10 % of rows)": forest_rows(f.E1, 0.10)}
    pk = peak_times(f.E1)
    out = {}
    for name, fl in flags.items():
        r = found_by_rows(f.E1, fl)
        if name == "Outside the normal range":          # our list says which kind it is: count only the right kind
            r["found"] = found_by_list(f.E1, f.anomalies(f.E1))["found"].to_numpy()
        false = half_half() if name == "Outside the normal range" else clean_alarms(fl)
        lead = []
        for k, s, p in pk[["kind", "start", "peak"]].itertuples(index=False):
            t = fl.index[fl.to_numpy(bool)]
            t = t[(t >= s - pd.Timedelta(minutes=10)) & (t <= p)]
            if len(t):
                lead.append((p - t[0]).total_seconds() / 60)
        out[name] = {"found %": 100 * float(r["found"].mean()), "found": int(r["found"].sum()), "planned": len(r),
                     "per kind %": {int(k): 100 * float(g["found"].mean()) for k, g in r.groupby("kind")},
                     "alarm where nothing is planned %": 100 * float(r["gap"].mean()),
                     "false alarms in the clean window": false, "false alarms per day": false / (25 / 6) * 24,
                     "warning before the peak (min)": float(np.median(lead)) if lead else None, "rows marked %": 100 * float(fl.mean())}
    return out


# =============================================================================== research question 2
def rq2() -> dict:
    on, ba = found_by_list(f.E1, f.anomalies(f.E1)), found_by_list(f.E1, f.anomalies(f.E1, True))
    both = on["found"] & ba["found"]
    late = (on["start"] - ba["start"]).dt.total_seconds() / 60
    return {"per kind": {int(k): {"online %": 100 * float(on.loc[g, "found"].mean()), "batch %": 100 * float(ba.loc[g, "found"].mean()),
                                  "later (min)": float(late[g & both].median())}
                         for k in f.KINDS for g in [on["kind"] == k]},
            "online %": 100 * float(on["found"].mean()), "batch %": 100 * float(ba["found"].mean()),
            "later (min)": float(late[both].median()),
            "false alarms online": half_half(), "false alarms batch": half_half(True)}


# =============================================================================== research question 3
def _thin(k: int, off: int) -> pd.DataFrame:
    """The 3 s export as if it had been recorded every 3*k seconds."""
    w = f.table(f.E1).iloc[off::k]
    step = 3 * k
    c = w.index >= f.CLEAN_START
    u = f._unchanged(w[f.FW].to_numpy(), f._seconds(w.index), (w["machine"] == f.RUNNING).to_numpy())
    frozen = max(30, 3 * step, np.nanmax(u[c]) + np.nanstd(u[c]))
    o = f.derive(w, step, frozen)
    lim = f.fit_limits(o, c)
    full = f.limits(f.E1)
    for s in ("air running", "air stopped", "power running", "power stopped", "weight"):
        lim[s] = full[s]
    return f.find(w, o, lim, step, 9 if k == 1 else 1.2 * step, frozen)


def rq3_sampling() -> list[dict]:
    rows = []
    for k in (1, 2, 3, 5, 10, 20):
        acc = []
        for off in range(min(k, 4)):
            r = found_by_list(f.E1, _thin(k, off))
            acc.append(r.groupby("kind")["found"].mean())
        m = pd.concat(acc, axis=1).mean(axis=1)
        rows.append({"interval s": 3 * k, "per kind %": {int(i): 100 * float(v) for i, v in m.items()}, "all %": 100 * float(m.mean()),
                     "rows per day and variable": 86400 // (3 * k)})
    return rows


def _deadband(x: np.ndarray, d: float) -> np.ndarray:
    """Which values an archive 'recording on change' with hysteresis d would store (d = 0: every change)."""
    rec = np.zeros(len(x), bool)
    last = np.nan
    for i, v in enumerate(x):
        if v != v:
            continue
        if last != last or (abs(v - last) > d + 1e-9 if d > 0 else round(v, 1) != round(last, 1)):
            rec[i] = True
            last = v
    return rec


def rq3_hysteresis() -> list[dict]:
    w0 = f.table(f.E1)
    c = w0.index >= f.CLEAN_START
    rows = []
    for d in (0.0, 0.1, 0.2, 0.5, 1.0, 2.0):
        w, stored = w0.copy(), {}
        for v in (f.CA, f.PW, f.FW):
            m = _deadband(w0[v].to_numpy(float), d)
            stored[v] = 100 * float(m.sum() / w0[v].notna().sum())
            w[v] = w0[v].where(m).ffill()
        u = f._unchanged(w[f.FW].to_numpy(), f._seconds(w.index), (w["machine"] == f.RUNNING).to_numpy())
        frozen = max(30, np.nanmax(u[c]) + np.nanstd(u[c]))
        o = f.derive(w, 3, frozen)
        r = found_by_list(f.E1, f.find(w, o, f.fit_limits(o, c), 3, 9, frozen))
        rows.append({"hysteresis": d, "rows stored %": stored, "per kind %": {int(k): 100 * float(g["found"].mean()) for k, g in r.groupby("kind")}})
    return rows


# =============================================================================== what the anomalies cause
def costs(export: str) -> dict:
    w, o, a = f.table(export), f.signals(export), f.anomalies(export)
    run = w["machine"] == f.RUNNING
    inside = pd.Series(0, index=w.index)
    for k, s, e in a[["kind", "start", "end"]].itertuples(index=False):
        inside.loc[s:e] = k
    clean = (w.index >= f.CLEAN_START) if export == f.E1 else np.zeros(len(w), bool)
    out = {"per kind": {}}
    def rate(m):
        return 1000 * float(o.loc[m, "bad bottles"].sum() / o.loc[m, "bottles"].sum())
    none = (inside == 0) & ~clean
    out["normal, no anomaly"] = rate(none)
    if export == f.E1:
        out["clean window"] = rate(pd.Series(clean, index=w.index))
    base = out["normal, no anomaly"]
    ncyc = int(f.cycles(export)["cycle"].max()) + 1
    st = f.stops(w)
    for k in f.KINDS:
        m = inside == k
        out["per kind"][k] = {"defective per 1,000": rate(m),
                              "extra defective bottles per anomaly": float((o.loc[m, "bad bottles"].sum() - base / 1000 * o.loc[m, "bottles"].sum()) / (a["kind"] == k).sum()),
                              "anomalies": int((a["kind"] == k).sum())}
    s3 = [st[(st["start"] >= s) & (st["start"] <= e) & (st["seconds"] <= f.SHORT_STOP_S[export])] for s, e in a.loc[a["kind"] == 3, ["start", "end"]].itertuples(index=False)]
    out["short stops"] = {"stops per anomaly": float(np.median([len(x) for x in s3])), "seconds per stop": float(np.median(np.concatenate([x["seconds"] for x in s3]))),
                          "lost seconds per anomaly": float(np.mean([x["seconds"].sum() for x in s3]))}
    for k, v, name in ((1, f.CA, "air"), (2, f.PW, "power")):
        d, n = w.loc[run & (inside == k), v].mean(), w.loc[run & none, v].mean()
        out[name] = {"average inside": float(d), "average normal": float(n), "higher %": 100 * float(d / n - 1)}
    ef = f.changes(export, f.STATE)
    ef = ef.index[ef == 1024]
    last = f.CLEAN_START if export == f.E1 else w.index.max()
    ef = ef[ef < last]
    hours = (last - w.index.min()).total_seconds() / 3600 if export == f.E1 else (w["machine"] != "no value").sum() * f.STEP[export] / 3600
    soon = pd.Timedelta(minutes=20)                     # counted from the START of an anomaly: an anomaly can also end because the machine fails
    out["Equipment Failure per hour in the 20 min after the start"] = {
        k: float(np.sum([((ef > t) & (ef <= t + soon)).sum() for t in a.loc[a["kind"] == k, "start"]]) / ((a["kind"] == k).sum() / 3)) for k in f.KINDS}
    out["Equipment Failure per hour, all time"] = float(len(ef) / hours)
    out["cycles"] = ncyc
    return out


# =============================================================================== forecast
def forecast_rule() -> dict:
    """Minutes after the start of a compressed-air anomaly (at 990 bottles per minute) until each kind starts."""
    p = places()
    return {**{k: p[k] - p[1] for k in f.KINDS if k != 1}, 1: f.CYCLE}


def anchors(export: str, a0, b0) -> pd.DatetimeIndex:
    """Start of every cycle as the forecast sees it: the compressed-air anomaly, or the predicted time if none was seen."""
    a = f.anomalies(export)
    seen = pd.DatetimeIndex(a.loc[(a["kind"] == 1) & (a["start"] >= a0) & (a["start"] < b0), "start"])
    long_ = pd.DatetimeIndex(a.loc[(a["kind"] == 1) & (a["minutes"] >= 2) & (a["start"] >= a0) & (a["start"] < b0), "start"])
    bpm = f.bottle_rate(export, center=False)
    out = [long_[0]]
    while True:
        nxt = out[-1] + pd.Timedelta(seconds=round(60 * f.CYCLE * 990 / bpm.asof(out[-1])))
        if nxt >= b0:
            return pd.DatetimeIndex(out)
        near = seen[np.abs((seen - nxt).total_seconds()) <= 1500]
        out.append(near[0] if len(near) else nxt)


def forecast_test() -> list[dict]:
    """At the start of every cycle: predict the next eight starts. Right = an anomaly of that kind starts within 15 minutes."""
    rows = []
    for name, export, a0, b0 in (("02.11.-04.11. 10:50", f.E1, LEARN_UNTIL, f.CLEAN_START), ("export of 20.11.2026", f.E2, f.table(f.E2).index.min(), f.table(f.E2).index.max())):
        a = f.anomalies(export)
        bpm = f.bottle_rate(export, center=False)
        t = anchors(export, a0, b0)
        for k, m in forecast_rule().items():
            real = pd.DatetimeIndex(a.loc[[same_kind(k, q) for q in a["kind"]], "start"])
            real = real[(real >= a0) & (real < b0)]
            p = pd.DatetimeIndex([x + pd.Timedelta(seconds=round(60 * m * 990 / bpm.asof(x))) for x in t])
            p = p[p < b0]
            off = np.array([np.abs((real - x).total_seconds()).min() / 60 for x in p])
            grid = pd.date_range(t[0], b0, freq="5min")
            any_ = np.array([np.abs((real - x).total_seconds()).min() / 60 for x in grid])
            rows.append({"tested on": name, "kind": k, "predictions": len(p), "right": int((off <= 15).sum()), "by chance %": 100 * float((any_ <= 15).mean()),
                         "typical error (min)": float(np.median(off[off <= 15])) if (off <= 15).any() else None})
    return rows


def forecast_next(hours: float = 12) -> pd.DataFrame:
    """The hours after the end of the data (cannot be checked with our files)."""
    end = f.table(f.E2).index.max()
    last = anchors(f.E2, f.table(f.E2).index.min(), end)[-1]
    scale = 990 / f.bottle_rate(f.E2, center=False).asof(last)
    rows, base = [], last
    while base < end + pd.Timedelta(hours=hours):
        for k, m in sorted(forecast_rule().items(), key=lambda x: x[1]):
            t = base + pd.Timedelta(seconds=round(60 * m * scale))
            if end < t <= end + pd.Timedelta(hours=hours):
                rows.append((t, k))
        base += pd.Timedelta(seconds=round(60 * f.CYCLE * scale))
    return pd.DataFrame(rows, columns=["time", "kind"]).sort_values("time").reset_index(drop=True)


# =============================================================================== everything into one file
def compute() -> dict:
    r = {"version": f.VERSION, "places": places(), "rq1": rq1(), "rq2": rq2(), "rq3 sampling": rq3_sampling(), "rq3 hysteresis": rq3_hysteresis(),
         "costs": {e: costs(e) for e in (f.E1, f.E2)}, "forecast test": forecast_test()}
    for e in (f.E1, f.E2):
        x = found_by_list(e, f.anomalies(e))
        a = f.anomalies(e)
        r[f"list {e}"] = {"anomalies": len(a), "in the clean window": int((a["start"] >= f.CLEAN_START).sum()) if e == f.E1 else None,
                          "per kind": {int(k): int((a["kind"] == k).sum()) for k in f.KINDS}, "median minutes": {int(k): float(v) for k, v in a.groupby("kind")["minutes"].median().items()},
                          "planned": len(x), "found at their time": int(x["found"].sum()), "found per kind %": {int(k): 100 * float(v) for k, v in x.groupby("kind")["found"].mean().items()},
                          "cycles": int(f.cycles(e)["cycle"].max()) + 1}
    return r


@lru_cache(maxsize=1)
def results() -> dict:
    """The saved results; recomputed if they belong to another version."""
    p = f.REPO / "results" / "results.json"
    if p.exists():
        r = json.loads(p.read_text())
        if r.get("version") == f.VERSION:
            return r
    return json.loads(json.dumps(compute(), default=float))


if __name__ == "__main__":
    import copa_data as CD
    res = compute()
    CD.atomic_write(f.REPO / "results" / "results.json", lambda tmp: Path(tmp).write_text(json.dumps(res, indent=1, default=float)))
    for e in (f.E1, f.E2):                              # the lists for colleagues (tab-separated, opens in Excel)
        a = f.anomalies(e).copy()
        a.insert(1, "anomaly", a["kind"].map(f.KINDS))
        a.insert(2, "variable", a["kind"].map(f.VARIABLE))
        a["minutes"] = a["minutes"].round(1)
        CD.atomic_write(f.REPO / "results" / f"anomalies_{e}.tsv", lambda tmp, a=a: a.to_csv(tmp, sep="\t", index=False))
    print("written results/results.json and results/anomalies_*.tsv")
