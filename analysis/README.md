# analysis/ - the anomalies of the COPA-DATA filler M7

**Corrected on 01.12.2026.** The earlier analysis (three variables, 162 episodes) was incomplete and partly wrong. What
changed is listed at the top of `notebooks/anomaly_findings_colab.ipynb`. The old scripts and results were removed (they are
still in the git history). The slides in `presentation/` are from before the correction: do not use them.

## The notebook
Open it with this link; it always loads the newest version that was pushed to branch `jbt`:
<https://colab.research.google.com/github/leon-adsk/copa/blob/jbt/notebooks/anomaly_findings_colab.ipynb>

* Every graph starts by itself (no Start cell, no login, no order). START and ZOOM change the time frame.
* The first graph of a Colab session gets the code and the small data file from GitHub (a few seconds, no Git LFS).
* `analysis/VERSION` and the version in the notebook belong together. If a page is older than GitHub, its graphs are drawn
  with the newest code and a yellow box with the link appears. Change both when the notebook changes.
* In VS Code: open the notebook with the kernel "copa (local)"; nothing is downloaded.

| file | what it does |
|---|---|
| `findings.py` | data, signals, limits from the clean window, the list of anomalies (8 kinds), the clock of the simulation |
| `questions.py` | research questions 1-3, costs, forecast; writes `results/results.json` and `results/anomalies_*.tsv` |
| `charts.py` | every graph and table of the notebook, START/ZOOM, version check |
| `build_data.py` | makes `data/m7_exports.npz` (4.5 MB) from the raw files and compares all 4,802,150 values: identical |
| `copa_data.py` | reads the raw zenon files in `data/txt` (Git LFS) |

```bash
uv run python analysis/build_data.py     # only needed if the raw files change (git lfs pull first)
uv run python analysis/questions.py      # recompute all results (about 15 s)
```

## Data and facts used (with source)
| fact | source |
|---|---|
| Columns: Date; Time; Variable name; value; Status. Ignore rows with status INVALID | COPA-DATA, mail 13.11.2026 |
| Export of 04.11.2026: two archives every 3 s, one on change. Export of 20.11.2026: every 10 s | mails 13.11. and 20.11.2026 |
| "plenty anomalies over and over again between October 29 and November 4th ~10:50; after that, so Nov 4 ~10:50 - 15:00, no anomalies occurred anymore" | mail 13.11.2026 |
| "There should be anomalies that show signs of degradation" | mail 13.11.2026 |
| Meaning of every variable | README.md, "Variable Descriptions" |

## Method
What never happens in the clean window (04.11.2026 10:50-15:00) is an anomaly. Limits = lowest and highest value in the clean
window, widened by one standard deviation (fair test: limits from one half of the window, anomalies counted in the other
half: 0). Marked rows of one signal less than 5 minutes apart are one anomaly; it lasts at least 1 minute.

| kind | variable | marked when (3 s recording) |
|---|---|---|
| 1 Compressed air rises | `Sim/Global/M7_CompAir` | > 33.2 running, > 2.3 stopped, or 60 s average > 30.1 |
| 2 Power rises | `Sim/Global/M7_Power` | > 11.4 running, or 60 s average > 10.3 |
| 3 Many short stops | `Sim/Global/M7.Status.CurMachSpeed` | at least 5 stops shorter than 10 s, less than 5 min apart (clean window: at most 4) |
| 4 Fill weight jumps | `Sim/Global/M7_FillWeight` | < 493.6 or > 506.1, or 60 s standard deviation > 2.53 |
| 5 Many defective bottles | `Sim/Global/M7.Admin.ProductData_DefectiveCount` | more than 67 per 1,000 in the last 60 s |
| 6 Fill weight slightly too high | `Sim/Global/M7_FillWeight` | median of the last 3 minutes > 501.0 (or < 499.0) |
| 7 Fill weight frozen | `Sim/Global/M7_FillWeight` | unchanged for at least 30 s while running (clean window: at most 6 s) |
| 8 Many defective bottles and fill weight jumps | both | rules 4 and 5 at the same time |

For the export of 20.11.2026 (10 s) the limits come from the clean window thinned to 9 s.

**Timetable.** The eight kinds come one after the other in a cycle of 240 minutes of simulation time (4:00 h, or 4:22 h while
the simulation fills about 905 instead of 990 bottles per minute). They start 0, 32, 59, 88, 123, 152, 179 and 209 minutes after
the compressed air rises. The rules do not use it; it serves as reference ("expected anomalies") for the research questions.

## Limits
1. The timetable is our finding, not a label from COPA-DATA. A few settings were chosen after we had seen it.
2. The clean window is only 4.17 hours: one false alarm there would be 5.8 per day.
3. If the jumps of kind 8 are too weak to be seen, it is counted as kind 5.
4. At 10 s recording (export of 20.11.2026) kinds 2, 3, 4 and 6 are found less often.
5. Archive settings were replayed on the 3 s export, not tested in zenon. Autoencoder, LSTM and a live test are open.
6. COPA-DATA gives no units; all values are shown as recorded.
