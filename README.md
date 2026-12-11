# copa

Anomaly analysis of logs from a simulated bottle filler (machine M07), recorded in Zenon. The work lives in [marimo](https://marimo.io) notebooks.

## Getting Started

Requires [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com). Run everything from the repo root.

```bash
git lfs pull    # fetch the data files
uv sync         # install dependencies
uv run marimo edit notebooks/anomaly_definition.py
```

| Notebook | Purpose |
|---|---|
| `exploration.py` | First look at the archives. Overwrites `data/master.csv` when run. |
| `master_wide_construction.py` | Pivots to one row per timestamp. Overwrites `data/master_wide.csv` when run. |
| `experiments.py` | Early anomaly detection attempts, superseded by the next notebook. |
| `anomaly_definition.py` | Main report: defines and labels the anomalies, writes `data/master_wide_labeled.csv` if it is missing. |

See [notebooks/NOTEBOOK_GUIDELINES.md](notebooks/NOTEBOOK_GUIDELINES.md) for how we write notebooks.

## Dataset
Two exports (Oct 29 to Nov 4 15:00, and Nov 4 15:00 to Nov 20, 2026) of three archives each. Archives `FP` and `17` are sampled cyclically, every 3 s in the first export and every 10 s in the second. Archive `07` logs on variable change.

Columns: Date, Time, Variable name, Value, Status

The meaning of values for each variable is described below. The meaning of each status value can be found in the [Zenon help](https://onlinehelp.copadata.com/Content.html?product=supervisor&version=1600&lang=en&id=24139). Rows with INVALID status must be ignored; the rest of the status does not matter for us. These rows are still present in `master.csv` and `master_wide.csv`.

Anomalies: the only known anomaly-free period is Nov 4 ~10:50 to 15:00. Anomalies occur from Oct 29 until then, and our analysis shows they resume after Nov 4 15:45 and continue to Nov 20.

## Variable Descriptions
1. M07.WS_Good_packages: Count of '"good" filled bottles (this excludes rejects / scrap / defective bottles) for current order
2. M07.WS_Tot_Packages: Count of total filled bottles for current order
3. M07.WS_Cur_Mach_Spd:  Current machine speed
4. Sim/Global/M7_FillWeight: Fill Weight of the current bottle
5. Sim/Global/M7.Admin.ProductData_DefectiveCount: Count of rejects / scrap / defective bottles for current order
6. Converter/Global/M07.Power: Current needed power input of the filler
7. Sim/Global/M7_Energy_incremental: Accumulated power consumption of the filler (carries over between orders)
8. Sim/Global/M7_CompAir_incremental: Accumulated compressed air consumption of the filler (carries over between orders)
9. Sim/Global/M7_CompAir: Current needed compressed air input of the filler
10. Sim/Global/M7_Power: same quantity as 6.), but the logged values differ slightly
11. Sim/Global/M7.Status.CurMachSpeed: same as 3.)
12. Sim/Global/M7.Status.MachSpeed: Target or nominal speed
13. Sim/Global/M7.Status.StateCurrent: Current state of the machine, as a PackML code (0 appears on invalid rows)
    - 1 Clearing
    - 2 Stopped
    - 3 Starting
    - 4 Idle
    - 5 Suspended
    - 6 Execute
    - 7 Stopping
    - 8 Aborting
    - 9 Aborted
    - 10 Holding
    - 11 Held
    - 12 Unholding
    - 13 Suspending
    - 14 Unsuspending
    - 15 Resetting
    - 16 Completing
    - 17 Complete
14. Sim/Global/M7.Status.UnitModeCurrent: Always 1 in our data on valid rows. Does not match 18.)
15. Sim/Global/M7.Admin.ProductData_ProcessedCount: Count of total filled bottles for current order
16. M07.WS_Cur_State: Current state of the machine, with different codes from 13.)
    - 0 Comm. Error
    - 1 Stopped
    - 2 Starting
    - 4 Prepared
    - 8 Lack
    - 16 Tailback
    - 32 Lack Branch Line
    - 64 Tailback Branch Line
    - 128 Operating
    - 256 Stopping
    - 512 Aborting
    - 1024 Equipment Failure
    - 2048 External Failure
    - 4096 Emergency Stop
    - 8192 Holding
    - 16384 Held
    - 32768 Idle
    - 65536 Unholding
    - 131072 Suspending
    - 262144 Unsuspending
    - 524288 Resetting
    - 1048576 Clearing
17. M07.WS_Cur_Prog: 1 = Production; 2 = Start Up; 4 = Run Down; 8 = Cleaning; 16 = Changeover; 32 = Maintenance; 64 = Break;
18. M07.WS_Cur_Mode: 1 = OFF; 2 = Manual; 4 = Semi-Automatic; 8 = Automatic

## Confidentiality
The data is not confidential, feel free to upload to Google Colab etc.
