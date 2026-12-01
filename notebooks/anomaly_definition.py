import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Defining Anomalies on `master_wide.csv`

    Thresholding every metric at three global standard deviations from the mean picks up a lot of scattered noise while hiding most of the actual anomalies. Pooling idle and active machine states stretches the standard deviation out, unfiltered `INVALID` rows inject zeros that skew `FillWeight` and `MachSpeed`, and single-sample spikes right at the end of a run (`Completing` to `Complete`) fire even during the clean window.

    This notebook works through a cleaner definition step by step. First we drop the `INVALID` rows (`master_wide.csv` does not carry Zenon's `status` column, but checking against `master.csv` shows that `StateCurrent == 0` matches all 272 cyclic `INVALID` timestamps between 15:00:10 and 15:45:20 on Nov 4). Then we restrict the continuous sensor checks to stable `Execute` periods (`StateCurrent == 6` with positive machine speed), fit our baselines on the known clean window from Nov 4 10:50 to 15:00, and score rolling windows instead of isolated rows.

    One data quirk to keep in mind is that the logging cadence shifts from roughly 3 seconds to 10 seconds at Nov 4 15:00. To keep both halves comparable, the rolling mean z-scores scale by $\sigma / \sqrt{n_w}$ using the actual sample count in each window, and the rolling defective rate uses a binomial standard error based on the number of bottles produced. We also track the rolling standard deviation ratio (which catches symmetric variance bursts in `FillWeight`) and flag `Equipment Failure` (`M07.WS_Cur_State` bit `1024`).
    """)
    return


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    return mo, np, pd, plt, sns


@app.cell
def _(pd):
    CLEAN_START = pd.Timestamp("2026-11-04 10:50:00")
    CLEAN_END = pd.Timestamp("2026-11-04 15:00:00")

    SENSOR_COLS = {
        "Power": "Sim/Global/M7_Power",
        "CompAir": "Sim/Global/M7_CompAir",
        "FillWeight": "Sim/Global/M7_FillWeight",
    }

    STATE_COL = "Sim/Global/M7.Status.StateCurrent"
    WS_STATE_COL = "M07.WS_Cur_State"
    SPEED_COL = "Sim/Global/M7.Status.CurMachSpeed"
    PROC_COL = "Sim/Global/M7.Admin.ProductData_ProcessedCount"
    DEF_COL = "Sim/Global/M7.Admin.ProductData_DefectiveCount"
    EQ_FAILURE_BIT = 1024
    return (
        CLEAN_END,
        CLEAN_START,
        DEF_COL,
        EQ_FAILURE_BIT,
        PROC_COL,
        SENSOR_COLS,
        SPEED_COL,
        STATE_COL,
        WS_STATE_COL,
    )


@app.cell
def _(pd):
    raw_df = (
        pd.read_csv("./data/master_wide.csv", parse_dates=["datetime"])
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    return (raw_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cleaning and feature preparation

    Before computing any scores, we remove rows with `StateCurrent == 0` or missing states, turn the cumulative package counters into within-run deltas so we can measure local defect rates, and isolate stable `Execute` segments with a one-sample margin on either side to stay clear of state transition glitches.
    """)
    return


@app.cell
def _(STATE_COL):
    def drop_invalid_rows(df):
        valid_state = df[STATE_COL].notna() & (df[STATE_COL] != 0)
        return df.loc[valid_state].reset_index(drop=True)

    return (drop_invalid_rows,)


@app.cell
def _(DEF_COL, PROC_COL, np):
    def add_package_deltas(df, max_dt_s=15.0):
        out = df.copy()
        dt_s = out["datetime"].diff().dt.total_seconds()
        d_proc = out.groupby("run_id")[PROC_COL].diff()
        d_def = out.groupby("run_id")[DEF_COL].diff()

        valid = (d_proc > 0) & (d_def >= 0) & (dt_s <= max_dt_s)
        out["d_proc"] = d_proc.where(valid, np.nan)
        out["d_def"] = d_def.where(valid, np.nan)
        return out

    return (add_package_deltas,)


@app.cell
def _(SPEED_COL, STATE_COL):
    def filter_stable_execute(df, margin=1):
        st = df[STATE_COL]
        mask = (st == 6) & (df[SPEED_COL] > 0)
        for k in range(1, margin + 1):
            mask &= (st.shift(k) == 6) & (st.shift(-k) == 6)
        return df.loc[mask].set_index("datetime")

    return (filter_stable_execute,)


@app.function
def get_run_bounds(df):
    return (
        df.groupby("run_id")["datetime"]
        .agg(start="min", end="max")
        .reset_index()
    )


@app.cell
def _(
    CLEAN_END,
    CLEAN_START,
    add_package_deltas,
    drop_invalid_rows,
    filter_stable_execute,
    mo,
    raw_df,
):
    clean_df = drop_invalid_rows(raw_df)
    exec_df = filter_stable_execute(add_package_deltas(clean_df), margin=1)
    run_bounds = get_run_bounds(clean_df)
    clean_mask = (exec_df.index >= CLEAN_START) & (exec_df.index <= CLEAN_END)

    mo.md(
        f"Loaded **{len(raw_df):,}** rows and kept **{len(clean_df):,}** valid rows "
        f"(dropped {len(raw_df) - len(clean_df):,}). That leaves **{len(exec_df):,}** stable `Execute` "
        f"samples across **{len(run_bounds)}** runs, with **{int(clean_mask.sum()):,}** samples in the clean window."
    )
    return clean_df, clean_mask, exec_df, run_bounds


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Clean-window baselines

    We estimate normal operating behavior from the anomaly-free window on Nov 4 (10:50 to 15:00) during stable `Execute`. Fitting baselines here keeps the anomalies themselves from inflating the thresholds.
    """)
    return


@app.cell
def _(pd):
    def fit_clean_baseline(df, mask, sensor_cols):
        cw = df.loc[mask]
        rows = {}
        for name, col in sensor_cols.items():
            s = cw[col].dropna()
            rows[name] = {
                "mean": s.mean(),
                "std": s.std(),
                "min": s.min(),
                "max": s.max(),
            }
        p0 = cw["d_def"].sum() / cw["d_proc"].sum()
        return pd.DataFrame(rows).T, float(p0)

    return (fit_clean_baseline,)


@app.cell
def _(SENSOR_COLS, clean_mask, exec_df, fit_clean_baseline, mo):
    sensor_baseline, baseline_def_rate = fit_clean_baseline(
        exec_df, clean_mask, SENSOR_COLS
    )
    mo.vstack([
        sensor_baseline.round(3),
        mo.md(f"Clean-window baseline defective rate: **{baseline_def_rate:.3%}**"),
    ])
    return baseline_def_rate, sensor_baseline


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Rolling anomaly scoring and equipment failure

    Each sensor gets two rolling scores: a mean z-score for sustained level shifts and a standard deviation ratio for variance spikes. Alongside those, we score the rolling defective bottle rate with a binomial z-score and flag `Equipment Failure` directly from `M07.WS_Cur_State`. All boolean flags are then aligned onto the full valid timeline so every signal is measured on the same hourly scale.
    """)
    return


@app.cell
def _(np):
    def rolling_mean_zscore(series, mu, sigma, window="5min", min_periods=5):
        roll = series.rolling(window, min_periods=min_periods)
        se = sigma / np.sqrt(roll.count())
        return (roll.mean() - mu).abs() / se

    return (rolling_mean_zscore,)


@app.function
def rolling_std_ratio(series, sigma, window="5min", min_periods=10):
    return series.rolling(window, min_periods=min_periods).std() / sigma


@app.cell
def _(np):
    def rolling_defective_zscore(d_def, d_proc, p0, window="5min", min_periods=5):
        r_proc = d_proc.rolling(window, min_periods=min_periods).sum()
        r_def = d_def.rolling(window, min_periods=min_periods).sum()
        rate = r_def / r_proc
        se = np.sqrt(p0 * (1.0 - p0) / r_proc)
        return (rate - p0) / se

    return (rolling_defective_zscore,)


@app.cell
def _(EQ_FAILURE_BIT, WS_STATE_COL):
    def flag_equipment_failure(df):
        bits = df[WS_STATE_COL].fillna(0).astype(int)
        flag = (bits & EQ_FAILURE_BIT) != 0
        flag.index = df["datetime"]
        return flag

    return (flag_equipment_failure,)


@app.cell
def _(clean_df, mo):
    window_ui = mo.ui.dropdown(
        options=["1min", "2min", "5min", "10min"],
        value="5min",
        label="Rolling Window",
    )
    z_thresh_ui = mo.ui.number(
        value=4.0, start=1.0, stop=10.0, step=0.5, label="Z-Score Threshold"
    )
    std_ratio_ui = mo.ui.number(
        value=1.5, start=1.0, stop=4.0, step=0.1, label="Std-Ratio Threshold"
    )
    date_range_ui = mo.ui.date_range(
        start=clean_df["datetime"].min().date(),
        stop=clean_df["datetime"].max().date(),
        label="Plot Range",
    )
    show_runs_ui = mo.ui.checkbox(value=True, label="Shade alternating runs")
    mo.hstack([window_ui, z_thresh_ui, std_ratio_ui, date_range_ui, show_runs_ui])
    return date_range_ui, show_runs_ui, std_ratio_ui, window_ui, z_thresh_ui


@app.cell
def _(
    SENSOR_COLS,
    baseline_def_rate,
    clean_df,
    exec_df,
    flag_equipment_failure,
    pd,
    rolling_defective_zscore,
    rolling_mean_zscore,
    sensor_baseline,
    std_ratio_ui,
    window_ui,
    z_thresh_ui,
):
    _w = window_ui.value
    _scores = {}

    for _name, _col in SENSOR_COLS.items():
        _mu = sensor_baseline.loc[_name, "mean"]
        _sd = sensor_baseline.loc[_name, "std"]
        _scores[f"{_name} (mean z)"] = rolling_mean_zscore(exec_df[_col], _mu, _sd, _w)
        _scores[f"{_name} (std ratio)"] = rolling_std_ratio(exec_df[_col], _sd, _w)

    _scores["DefectiveRate (z)"] = rolling_defective_zscore(
        exec_df["d_def"], exec_df["d_proc"], baseline_def_rate, _w
    )

    scores_df = pd.DataFrame(_scores, index=exec_df.index)

    _exec_flags = pd.DataFrame(
        {
            col: (scores_df[col] > std_ratio_ui.value)
            if "std ratio" in col
            else (scores_df[col] > z_thresh_ui.value)
            for col in scores_df.columns
        },
        index=exec_df.index,
    )

    # Align all signals onto the full valid timeline so Equipment Failure & Execute
    # signals share the exact same index and hourly "% of hour" scale.
    flags_df = _exec_flags.reindex(clean_df["datetime"], fill_value=False)
    flags_df["Equipment Failure"] = flag_equipment_failure(clean_df)
    return (flags_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Period summary and discrete episodes

    To sanity-check how the thresholds behave, we compare the percentage of flagged time and the number of distinct episodes before the clean window, inside the clean window, and after Nov 4 15:00.

    One interesting result stands out for `Equipment Failure` (`WS_Cur_State` bit `1024`): it shows up at roughly 9% to 12% of the time in every period, including 9 episodes inside the Nov 4 clean window (each lasting a few minutes). That suggests routine simulated micro-stoppages rather than one of the injected anomalies, though keeping it in the table makes it easy to compare side by side with the sensor signals.
    """)
    return


@app.cell
def _(pd):
    def extract_episodes(flag_series, max_gap="2min"):
        hits = flag_series[flag_series].index
        if len(hits) == 0:
            return pd.DataFrame(columns=["start", "end", "duration_min", "n_samples"])

        gap = hits.to_series().diff() > pd.Timedelta(max_gap)
        ep_id = gap.cumsum()
        episodes = (
            hits.to_series()
            .groupby(ep_id)
            .agg(start="min", end="max", n_samples="size")
            .reset_index(drop=True)
        )
        episodes["duration_min"] = (
            (episodes["end"] - episodes["start"]).dt.total_seconds() / 60.0
        ).round(2)
        return episodes[["start", "end", "duration_min", "n_samples"]]

    return (extract_episodes,)


@app.cell
def _(CLEAN_END, CLEAN_START, extract_episodes, flags_df, np, pd):
    _periods = np.where(
        flags_df.index < CLEAN_START,
        "1_pre_clean (3s)",
        np.where(flags_df.index <= CLEAN_END, "2_clean_window (3s)", "3_post_clean (10s)"),
    )

    _summary_rows = []
    for _col in flags_df.columns:
        _row = {"signal": _col}
        for _p in ["1_pre_clean (3s)", "2_clean_window (3s)", "3_post_clean (10s)"]:
            _sub = flags_df.loc[_periods == _p, _col]
            _row[f"{_p} %"] = round(float(_sub.mean() * 100), 2)
            _row[f"{_p} eps"] = len(extract_episodes(_sub))
        _summary_rows.append(_row)

    period_summary = pd.DataFrame(_summary_rows)
    period_summary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Anomaly timeline

    Each panel below shows what share of every hour was flagged by that signal. Alternating gray background bands separate consecutive production runs, and the gold band highlights the known clean window on top. Zooming into a shorter date range with the controls above makes individual runs and bursts much easier to read.
    """)
    return


@app.cell
def _(CLEAN_END, CLEAN_START, plt, sns):
    def plot_anomaly_timeline(flags, bounds, start_dt, end_dt, show_runs=True):
        hourly = (flags.loc[start_dt:end_dt].resample("1h").mean() * 100.0).reset_index()
        long = hourly.melt(id_vars="datetime", var_name="signal", value_name="pct_hour")

        g = sns.relplot(
            data=long,
            x="datetime",
            y="pct_hour",
            row="signal",
            kind="line",
            height=1.7,
            aspect=6.5,
            facet_kws={"sharey": False},
            linewidth=1.2,
            zorder=3,
        )

        vis_runs = bounds[(bounds["end"] >= start_dt) & (bounds["start"] <= end_dt)]
        shaded_runs = vis_runs[vis_runs["run_id"] % 2 == 1]

        for ax in g.axes.flat:
            line = ax.lines[0] if ax.lines else None
            if line is not None:
                ax.fill_between(line.get_xdata(), line.get_ydata(), alpha=0.25, zorder=2)
            if show_runs:
                for row in shaded_runs.itertuples(index=False):
                    s = max(row.start, start_dt)
                    e = min(row.end, end_dt)
                    ax.axvspan(s, e, color="#cbd5e1", alpha=0.4, lw=0, zorder=0)
            if CLEAN_END >= start_dt and CLEAN_START <= end_dt:
                ax.axvspan(
                    max(CLEAN_START, start_dt),
                    min(CLEAN_END, end_dt),
                    color="#fde68a",
                    alpha=0.8,
                    lw=0,
                    zorder=1,
                )
            ax.set_ylabel("% hr")

        g.set_titles("{row_name}")
        g.figure.subplots_adjust(top=0.93)
        g.figure.suptitle(
            "Hourly % of Time Flagged (Alternating Gray = Runs | Gold = Clean Window)"
        )
        plt.xticks(rotation=45, ha="right")
        return g.figure

    return (plot_anomaly_timeline,)


@app.cell
def _(
    date_range_ui,
    flags_df,
    pd,
    plot_anomaly_timeline,
    run_bounds,
    show_runs_ui,
):
    _start = pd.Timestamp(date_range_ui.value[0])
    _end = pd.Timestamp(date_range_ui.value[1]) + pd.Timedelta(days=1)
    plot_anomaly_timeline(flags_df, run_bounds, _start, _end, show_runs=show_runs_ui.value)
    return


@app.cell
def _(flags_df, mo):
    inspect_signal_ui = mo.ui.dropdown(
        options=list(flags_df.columns),
        value="Equipment Failure",
        label="Inspect Episodes For",
    )
    inspect_signal_ui
    return (inspect_signal_ui,)


@app.cell
def _(extract_episodes, flags_df, inspect_signal_ui):
    top_episodes = (
        extract_episodes(flags_df[inspect_signal_ui.value])
        .sort_values("duration_min", ascending=False)
        .head(15)
    )
    top_episodes
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Why run-level defective counts look flat

    When you compare cumulative package counts across runs, both good and defective totals look surprisingly steady. Each production order targets around 60k to 65k good bottles, so a troubled run simply stays active a little longer to reach its target. On top of that, defective bursts usually last only 5 to 10 minutes out of a 100-minute run, so a brief meltdown where 15% to 47% of bottles are defective barely nudges the overall run percentage above the 4% baseline. Plotting whole-run defective percentage against the peak rolling defective rate makes those hidden bursts immediately visible.
    """)
    return


@app.cell
def _(DEF_COL, PROC_COL):
    def summarize_run_defects(clean_df, exec_df, window="5min"):
        totals = clean_df.groupby("run_id").agg(
            processed=(PROC_COL, "max"),
            defective=(DEF_COL, "max"),
        )
        totals["run_def_pct"] = totals["defective"] / totals["processed"] * 100.0

        r_proc = exec_df["d_proc"].rolling(window, min_periods=5).sum()
        r_def = exec_df["d_def"].rolling(window, min_periods=5).sum()
        peak_rate = (r_def / r_proc * 100.0).groupby(exec_df["run_id"]).max()

        return totals.join(peak_rate.rename("peak_rolling_def_pct")).dropna()

    return (summarize_run_defects,)


@app.cell
def _(
    baseline_def_rate,
    clean_df,
    exec_df,
    plt,
    sns,
    summarize_run_defects,
    window_ui,
):
    _run_def = summarize_run_defects(clean_df, exec_df, window=window_ui.value)

    _fig, _ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(
        data=_run_def,
        x="run_def_pct",
        y="peak_rolling_def_pct",
        alpha=0.7,
        ax=_ax,
    )
    _ax.axvline(baseline_def_rate * 100, color="gold", ls="--", label="Clean baseline (~4.0%)")
    _ax.set_xlabel("Whole-Run Defective %")
    _ax.set_ylabel(f"Peak {window_ui.value} Rolling Defective %")
    _ax.set_title("Run-Level Defective % Hides Short High-Rate Bursts")
    _ax.legend()
    _fig
    return


if __name__ == "__main__":
    app.run()
