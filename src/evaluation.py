"""
Evaluation Metrics for Early Warning Anomaly Detection (Research Questions 1, 2, 3).

Computes the exact metrics specified in the COPA-DATA project specification (Slide 9):
1. Event-based Precision, Recall, and F1-Score
2. False Alarms per Operating Day (FAR/day) during the healthy period
3. Achievable Lead Time before Failure (hours/minutes between first sustained early warning
   in the degradation window and the actual failure onset)
4. Batch vs. Online Streaming comparison (alarm persistence filter & detection latency)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Sequence


@dataclass
class EvaluationResult:
    model_name: str
    archive_config: str
    mode: str  # "batch" or "online_stream"
    point_precision: float
    point_recall: float
    event_precision: float
    event_recall: float
    event_f1: float
    false_alarms_per_day: float
    lead_time_hours: float
    first_warning_timestamp: str


def apply_online_persistence_filter(
    raw_Flags: Sequence[int], min_consecutive: int = 5
) -> List[int]:
    """
    Simulates online streaming alarm logic (Research Question 2):
    Triggers an active warning only after `min_consecutive` anomalous samples in a row
    to suppress transient process spikes (e.g. batch changeovers or speed steps).
    """
    filtered: List[int] = []
    streak = 0
    for flag in raw_Flags:
        if flag == 1:
            streak += 1
        else:
            streak = 0
        filtered.append(1 if streak >= min_consecutive else 0)
    return filtered


def count_alarm_episodes(flags: Sequence[int], cooldown_steps: int = 10) -> int:
    """Groups contiguous or closely spaced alarm flags into discrete alarm episodes/events."""
    episodes = 0
    in_alarm = False
    gap = 0
    for f in flags:
        if f == 1:
            if not in_alarm:
                episodes += 1
                in_alarm = True
            gap = 0
        else:
            if in_alarm:
                gap += 1
                if gap >= cooldown_steps:
                    in_alarm = False
    return episodes


def evaluate_predictions(
    timestamps: Sequence[str],
    is_degrading: Sequence[int],
    is_fault: Sequence[int],
    pred_flags: Sequence[int],
    sampling_interval_s: int,
    model_name: str,
    archive_config: str = "A1_Cyclic_3s_NoHyst",
    mode: str = "batch",
) -> EvaluationResult:
    """
    Evaluates anomaly detection predictions against ground-truth degradation and failure windows.
    """
    n = len(pred_flags)
    assert n == len(is_degrading) == len(is_fault) == len(timestamps)

    # Point-wise precision & recall on the anomalous (degrading + fault) window
    tp = sum(1 for y, p in zip(is_degrading, pred_flags) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(is_degrading, pred_flags) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(is_degrading, pred_flags) if y == 1 and p == 0)

    point_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    point_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # False alarms per operating day during the healthy period (is_degrading == 0)
    healthy_flags = [p for y, p in zip(is_degrading, pred_flags) if y == 0]
    healthy_hours = (len(healthy_flags) * sampling_interval_s) / 3600.0
    healthy_days = max(1e-6, healthy_hours / 24.0)
    cooldown = max(1, int(300 // sampling_interval_s))  # 5-minute episode grouping
    false_alarm_episodes = count_alarm_episodes(healthy_flags, cooldown_steps=cooldown)
    false_alarms_per_day = false_alarm_episodes / healthy_days

    # Event-based precision & recall:
    # Did the detector successfully detect the degradation event before failure?
    degrading_pre_fault_indices = [
        i for i in range(n) if is_degrading[i] == 1 and is_fault[i] == 0
    ]
    detected_pre_fault = any(pred_flags[i] == 1 for i in degrading_pre_fault_indices)
    true_event_detections = 1 if detected_pre_fault else 0
    event_recall = 1.0 if detected_pre_fault else 0.0
    total_predicted_events = true_event_detections + false_alarm_episodes
    event_precision = (
        true_event_detections / total_predicted_events
        if total_predicted_events > 0
        else 0.0
    )
    event_f1 = (
        2 * event_precision * event_recall / (event_precision + event_recall)
        if (event_precision + event_recall) > 0
        else 0.0
    )

    # Lead time before failure (hours before first is_fault == 1)
    fault_indices = [i for i in range(n) if is_fault[i] == 1]
    failure_idx = fault_indices[0] if fault_indices else n - 1
    failure_dt = datetime.strptime(timestamps[failure_idx], "%Y-%m-%d %H:%M:%S")

    # Find first sustained alarm inside the degradation window prior to failure
    first_warn_idx = None
    for i in degrading_pre_fault_indices:
        if pred_flags[i] == 1:
            first_warn_idx = i
            break

    if first_warn_idx is not None:
        warn_dt = datetime.strptime(timestamps[first_warn_idx], "%Y-%m-%d %H:%M:%S")
        lead_time_hours = (failure_dt - warn_dt).total_seconds() / 3600.0
        first_warn_ts = timestamps[first_warn_idx]
    else:
        lead_time_hours = 0.0
        first_warn_ts = "Not detected before failure"

    return EvaluationResult(
        model_name=model_name,
        archive_config=archive_config,
        mode=mode,
        point_precision=round(point_precision, 4),
        point_recall=round(point_recall, 4),
        event_precision=round(event_precision, 4),
        event_recall=round(event_recall, 4),
        event_f1=round(event_f1, 4),
        false_alarms_per_day=round(false_alarms_per_day, 2),
        lead_time_hours=round(lead_time_hours, 2),
        first_warning_timestamp=first_warn_ts,
    )

