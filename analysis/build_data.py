"""
build_data.py - make the small data file the notebook uses, and check it value by value against the raw files.

    raw:    data/txt/*.TXT        the six zenon exports as delivered (Git LFS, 412 MB)
    result: data/m7_exports.npz   the same values (INVALID rows left out), a few MB, a normal git file (not LFS)

Nothing is changed, rounded or added: all recorded values have at most one decimal, so they are stored as whole numbers
(value x 10). Run from the repo root:   uv run python analysis/build_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import copa_data as CD  # noqa: E402

OUT = CD.REPO / "data" / "m7_exports.npz"
MISSING = np.iinfo(np.int32).min


def build() -> dict:
    out = {}
    for exp in CD.EXPORTS:
        raw = CD.load_raw(exp)
        cyc = pd.concat([raw["FP"], raw["17"]], ignore_index=True)
        grid = np.sort(cyc["timestamp"].unique())                       # every timestamp of the cyclic archives
        out[f"{exp}|time"] = grid.astype("datetime64[ms]").astype(np.int64)
        valid = cyc[~cyc["INVALID"]]
        wide = valid.pivot_table(index="timestamp", columns="Variable name", values="value", aggfunc="last").reindex(grid)
        for v in wide.columns:
            x = wide[v].to_numpy()
            ten = np.round(x * 10)
            assert np.nanmax(np.abs(ten - x * 10)) < 1e-6, v            # at most one decimal
            out[f"{exp}|cyclic|{v}"] = np.where(np.isnan(x), MISSING, np.nan_to_num(ten)).astype(np.int32)
        chg = raw["07"][~raw["07"]["INVALID"]]
        for v, g in chg.groupby("Variable name"):                       # archive 07: a row only when the value changes
            g = g.sort_values("timestamp", kind="stable")
            out[f"{exp}|change|{v}|time"] = g["timestamp"].to_numpy().astype("datetime64[ms]").astype(np.int64)
            out[f"{exp}|change|{v}|value"] = g["value"].to_numpy().astype(np.int32)
        files = []
        for arch, df in raw.items():
            files.append([CD.EXPORTS[exp]["files"][arch], "on change" if arch == "07" else f"every {CD.EXPORTS[exp]['cyclic_s']} s",
                          str(len(df)), str(int(df["INVALID"].sum())), str(df["timestamp"].min())[:19], str(df["timestamp"].max())[:19]])
        out[f"{exp}|files"] = np.array(files)
        first = CD.TXT_DIR / CD.EXPORTS[exp]["files"]["FP"]
        with open(first, encoding="latin-1") as f:
            out[f"{exp}|first rows"] = np.array([f.readline().rstrip("\n") for _ in range(6)])
    return out


def check() -> str:
    """Read both, the raw files and the small file, and compare every value."""
    z = np.load(OUT)
    n = 0
    for exp in CD.EXPORTS:
        raw = CD.load_raw(exp)
        cyc = pd.concat([raw["FP"], raw["17"]], ignore_index=True)
        t = pd.DatetimeIndex(z[f"{exp}|time"].astype("datetime64[ms]"))
        for v, g in cyc[~cyc["INVALID"]].groupby("Variable name"):
            g = g.drop_duplicates("timestamp", keep="last")
            x = pd.Series(z[f"{exp}|cyclic|{v}"], index=t)
            x = x[x != MISSING] / 10
            assert len(x) == len(g) and np.array_equal(x.reindex(g["timestamp"]).to_numpy(), g["value"].to_numpy()), v
            n += len(g)
        for v, g in raw["07"][~raw["07"]["INVALID"]].groupby("Variable name"):
            g = g.sort_values("timestamp", kind="stable")
            assert np.array_equal(z[f"{exp}|change|{v}|value"], g["value"].to_numpy().astype(np.int32)), v
            n += len(g)
    return f"{n:,} values compared with data/txt/*.TXT: all identical"


if __name__ == "__main__":
    data = build()
    CD.atomic_write(OUT, lambda tmp: np.savez_compressed(tmp, **data))
    print(f"written {OUT.relative_to(CD.REPO)}: {OUT.stat().st_size / 1e6:.1f} MB")
    print(check())
