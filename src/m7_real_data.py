"""
Real data of machine M7 from COPA-DATA's zenon exports (the files in data/txt/ on main).

Turns the three raw zenon archive exports into analysis-ready tables in data/processed/.
Nothing here generates, simulates or injects data: every value comes from the exports.

The exports (all machine M7, 29.10.2026 06:50 to 04.11.2026 15:00):
    FP  FP261104141238_FP.TXT   11 PackML-style tags (Sim/Global/M7...), cyclic every 3 s
    17  17261104141251_17.TXT   3 Weihenstephan tags (M07.WS_...) + converter power, cyclic every 3 s
    07  07261104141229_07.TXT   3 Weihenstephan state/program/mode tags, recorded on change

Run from the repo root:
    .venv/bin/python src/m7_real_data.py              # raw files from data/txt/ or data/zenon_raw/
    .venv/bin/python src/m7_real_data.py --raw-dir X  # raw files from folder X

Each raw file is checked against the SHA-256 in its Git LFS pointer, so the outputs are
guaranteed to come from exactly the files committed on main. A Git LFS pointer file (what
you get when git-lfs is not installed) is rejected with an error instead of being parsed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
RAW_DIRS = [REPO / "data" / "txt", REPO / "data" / "zenon_raw"]
OUT_DIR = REPO / "data" / "processed"

# key: (file name, sha256 and size from the Git LFS pointer on main)
EXPORTS = {
    "FP": ("FP261104141238_FP.TXT", "94b26dfa0ef09912c85cc3c686b79bcb39dac8df628583d99c7ad798e7e07cc6", 188_232_117),
    "17": ("17261104141251_17.TXT", "0ba95843ceaf0df6df9c275fe88e310d76f1dbc25115ed68e4aa3db3018f75b7", 57_698_236),
    "07": ("07261104141229_07.TXT", "144021950b5036f273bc56b875584005c50ba6e58a24fe9658b336d640285966", 366_741),
}

# zenon tag -> column name. Units are not part of the export, so none are claimed here.
FP_TAGS = {
    "Sim/Global/M7.Status.StateCurrent": "state",
    "Sim/Global/M7.Status.UnitModeCurrent": "unit_mode",
    "Sim/Global/M7.Status.MachSpeed": "speed_setpoint",
    "Sim/Global/M7.Status.CurMachSpeed": "speed",
    "Sim/Global/M7_Power": "power",
    "Sim/Global/M7_CompAir": "comp_air",
    "Sim/Global/M7_FillWeight": "fill_weight",
    "Sim/Global/M7_Energy_incremental": "energy_total",      # cumulative, despite the name
    "Sim/Global/M7_CompAir_incremental": "comp_air_total",   # cumulative, despite the name
    "Sim/Global/M7.Admin.ProductData_ProcessedCount": "processed_count",
    "Sim/Global/M7.Admin.ProductData_DefectiveCount": "defective_count",
}
WS17_TAGS = {
    "M07.WS_Good_packages": "good_packages",
    "M07.WS_Tot_Packages": "total_packages",
    "M07.WS_Cur_Mach_Spd": "speed",
    "Converter/Global/M07.Power": "converter_power",
}
WS07_TAGS = {
    "M07.WS_Cur_State": "ws_state",
    "M07.WS_Cur_Prog": "ws_program",
    "M07.WS_Cur_Mode": "ws_mode",
}

# PackML state numbers (ISA-TR88.00.02)
PACKML_STATES = {
    1: "Clearing", 2: "Stopped", 3: "Starting", 4: "Idle", 5: "Suspended", 6: "Execute",
    7: "Stopping", 8: "Aborting", 9: "Aborted", 10: "Holding", 11: "Held", 12: "Unholding",
    13: "Suspending", 14: "Unsuspending", 15: "Resetting", 16: "Completing", 17: "Complete",
}

INT_COLS = ["state", "unit_mode", "speed_setpoint", "speed", "processed_count", "defective_count"]


# --------------------------------------------------------------------------- raw files
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def locate_export(key: str, raw_dirs: list[Path] | None = None) -> Path:
    """Path of a raw export. Raises if it is missing, an LFS pointer, or not the committed file."""
    name, sha, size = EXPORTS[key]
    problems = []
    for d in raw_dirs or RAW_DIRS:
        p = d / name
        if not p.exists():
            continue
        if p.read_bytes()[:40].startswith(b"version https://git-lfs"):
            problems.append(f"{p} is a Git LFS pointer, not the data (install git-lfs, then `git lfs pull`)")
            continue
        if p.stat().st_size != size:
            problems.append(f"{p} has {p.stat().st_size:,} bytes, expected {size:,}")
            continue
        return p
    searched = ", ".join(str(d) for d in (raw_dirs or RAW_DIRS))
    raise FileNotFoundError(f"Real export {name} not found in {searched}.\n  " + "\n  ".join(problems))


def read_export(path: Path) -> pd.DataFrame:
    """Raw zenon export -> long table (ts, tag, value, status), exactly as recorded."""
    df = pd.read_csv(path, sep=";", header=None, names=["date", "time", "tag", "value", "status"],
                     dtype={"date": str, "time": str, "tag": str, "value": float, "status": str})
    df["ts"] = pd.to_datetime(df["date"] + " " + df["time"], format="%d.%m.%Y %H:%M:%S.%f")
    df["status"] = df["status"].str.strip()
    invalid = df["status"].str.contains("INVALID", na=False)
    if invalid.any():
        raise ValueError(f"{path.name}: {int(invalid.sum())} records flagged INVALID - handle them explicitly")
    return df[["ts", "tag", "value", "status"]]


# --------------------------------------------------------------------------- tables
def counter_increments(counter: pd.Series) -> pd.Series:
    """Per-sample increments of a counter that restarts from 0 (a drop means it restarted)."""
    d = counter.diff()
    d = d.where(d >= 0, counter)  # after a restart the counter value is the increment
    return d.fillna(0).astype(int)


def wide(long: pd.DataFrame, tags: dict[str, str], source: str) -> tuple[pd.DataFrame, int]:
    missing = sorted(set(tags) - set(long["tag"].unique()))
    if missing:
        raise ValueError(f"{source}: tags missing from export: {missing}")
    w = long[long["tag"].isin(tags)].pivot_table(index="ts", columns="tag", values="value", aggfunc="last")
    w = w[list(tags)].rename(columns=tags)
    n_holes = int(w.isna().sum().sum())
    w = w.ffill()                 # zero-order hold, as zenon reconstructs archives
    w = w.dropna()                # rows before every tag has its first value (start of export)
    w.index.name = "ts"
    return w, n_holes


def fp_table(long: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    w, holes = wide(long, FP_TAGS, "FP")
    w[INT_COLS] = w[INT_COLS].round().astype(int)
    w.insert(1, "state_name", w["state"].map(PACKML_STATES).fillna("Unknown"))
    w["producing"] = w["state"] == 6
    w["batch"] = (w["processed_count"].diff() < 0).cumsum().astype(int) + 1
    w["packages"] = counter_increments(w["processed_count"])
    w["defects"] = counter_increments(w["defective_count"])
    w["energy_step"] = w["energy_total"].diff().clip(lower=0).fillna(0).round(4)
    w["comp_air_step"] = w["comp_air_total"].diff().clip(lower=0).fillna(0).round(4)
    return w, holes


def ws17_table(long: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    w, holes = wide(long, WS17_TAGS, "17")
    w[["good_packages", "total_packages", "speed"]] = w[["good_packages", "total_packages", "speed"]].round().astype(int)
    return w, holes


def ws07_events(long: pd.DataFrame) -> pd.DataFrame:
    e = long[long["tag"].isin(WS07_TAGS)].copy()
    e["tag"] = e["tag"].map(WS07_TAGS)
    e["value"] = e["value"].round().astype(int)
    return e[["ts", "tag", "value"]].sort_values("ts").reset_index(drop=True)


def minute_table(fp: pd.DataFrame) -> pd.DataFrame:
    """1-minute summary of the FP table (for quick plots). Execute-only means ignore stopped samples."""
    ex = fp["producing"]
    r = fp.resample("1min")
    out = pd.DataFrame({
        "state": r["state"].agg(lambda s: s.mode().iat[0] if len(s) else np.nan),
        "execute_share": r["producing"].mean(),
        "packages": r["packages"].sum(),
        "defects": r["defects"].sum(),
        "speed": r["speed"].mean(),
        "power": r["power"].mean(),
        "comp_air": r["comp_air"].mean(),
        "power_execute": fp["power"].where(ex).resample("1min").mean(),
        "comp_air_execute": fp["comp_air"].where(ex).resample("1min").mean(),
        "fill_weight_execute": fp["fill_weight"].where(ex).resample("1min").mean(),
        "batch": r["batch"].last(),
        "samples": r["state"].size(),
    })
    out = out[out["samples"] > 0]
    out["state"] = out["state"].astype(int)
    out.insert(1, "state_name", out["state"].map(PACKML_STATES).fillna("Unknown"))
    out["batch"] = out["batch"].astype(int)
    return out.round(4)


# --------------------------------------------------------------------------- main
def write_csv(df: pd.DataFrame, path: Path, index: bool = True) -> None:
    # Write to local temp, then move into place: writing in place inside a synced folder
    # (OneDrive) can time out while the previous version is still uploading.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / path.name
        df.to_csv(tmp_path, index=index, compression={"method": "gzip", "compresslevel": 9, "mtime": 0},
                  date_format="%Y-%m-%d %H:%M:%S.%f")
        shutil.move(tmp_path, path)


def write_text(text: str, path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / path.name
        tmp_path.write_text(text)
        shutil.move(tmp_path, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, action="append", help="folder with the raw .TXT exports")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict = {"created_by": "src/m7_real_data.py", "sources": {}, "outputs": {}}
    longs = {}
    for key in EXPORTS:
        path = locate_export(key, args.raw_dir)
        name, sha, size = EXPORTS[key]
        actual = sha256_of(path)
        if actual != sha:
            raise ValueError(f"{path}: sha256 {actual} does not match the LFS pointer on main ({sha})")
        longs[key] = read_export(path)
        lg = longs[key]
        manifest["sources"][key] = {
            "file": name, "sha256": sha, "bytes": size, "records": len(lg),
            "tags": sorted(lg["tag"].unique()), "first": str(lg["ts"].min()), "last": str(lg["ts"].max()),
        }
        print(f"read {name}: {len(lg):,} records, sha256 verified")

    fp, fp_holes = fp_table(longs["FP"])
    ws17, ws17_holes = ws17_table(longs["17"])
    ws07 = ws07_events(longs["07"])
    m1 = minute_table(fp)

    outputs = {
        "m7_fp_3s.csv.gz": (fp, True, f"FP export on its 3 s timestamps; {fp_holes} missing cells forward-filled"),
        "m7_ws17_3s.csv.gz": (ws17, True, f"17 export on its 3 s timestamps; {ws17_holes} missing cells forward-filled"),
        "m7_ws07_events.csv.gz": (ws07, False, "07 export, one row per recorded change"),
        "m7_fp_1min.csv.gz": (m1, True, "1-minute summary of m7_fp_3s"),
    }
    for fname, (df, index, note) in outputs.items():
        write_csv(df, args.out_dir / fname, index=index)
        manifest["outputs"][fname] = {"rows": len(df), "columns": list(df.columns), "note": note}
        print(f"wrote {fname}: {len(df):,} rows")

    write_text(json.dumps(manifest, indent=2) + "\n", args.out_dir / "manifest.json")
    print("wrote manifest.json")


if __name__ == "__main__":
    main()
