"""
Online Streaming Anomaly Detection Pipeline with zenon OPC UA Server (AP4).

Demonstrates how the trained ML anomaly detector connects to a zenon Process Gateway
OPC UA Server (`opc.tcp://<zenon-host>:4840`), reads live process variables in a
sliding buffer, applies the online persistence filter, and writes back:
- `Sim/PdM/AnomalyScore` (REAL)
- `Sim/PdM/EarlyWarningAlarm` (BOOL)
- `Sim/PdM/RootCauseVariable` (STRING)
for visualization in a zenon HMI screen / Alarm Message List (AML).
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Deque, Dict, List


class OnlineStreamProcessor:
    """
    Stateful streaming wrapper around a trained anomaly detector for AP4 (RQ2).
    Maintains a sliding window buffer and consecutive-alarm persistence counter.
    """

    def __init__(
        self,
        detector,
        feature_names: List[str],
        window_size: int = 20,
        persistence_steps: int = 6,
    ):
        self.detector = detector
        self.feature_names = feature_names
        self.buffer: Deque[List[float]] = deque(maxlen=window_size)
        self.persistence_steps = persistence_steps
        self.consecutive_anomalies = 0

    def step(self, current_values: Dict[str, float], state_current: int) -> Dict[str, object]:
        """Processes a single live timestamp from the zenon OPC UA subscription."""
        vec = [float(current_values[name]) for name in self.feature_names]
        self.buffer.append(vec)

        # Suppress false alarms during machine idle/reset states
        if state_current not in (6, 11):
            self.consecutive_anomalies = 0
            return {
                "anomaly_score": 0.0,
                "threshold": float(self.detector.threshold),
                "raw_alarm": False,
                "early_warning_alarm": False,
                "top_contributing_var": "None (Idle)",
            }

        flags, scores = self.detector.predict(list(self.buffer))
        latest_flag = int(flags[-1])
        latest_score = float(scores[-1])

        if latest_flag == 1:
            self.consecutive_anomalies += 1
        else:
            self.consecutive_anomalies = 0

        confirmed_alarm = self.consecutive_anomalies >= self.persistence_steps

        # Identify which variable deviated most from its healthy baseline mean/std
        z_devs = [
            (
                abs(vec[j] - self.detector.means[j]) / self.detector.stds[j],
                self.feature_names[j],
            )
            for j in range(len(self.feature_names))
        ]
        _, top_var = max(z_devs, key=lambda item: item[0])

        return {
            "anomaly_score": round(latest_score, 4),
            "threshold": round(float(self.detector.threshold), 4),
            "raw_alarm": bool(latest_flag),
            "early_warning_alarm": confirmed_alarm,
            "top_contributing_var": top_var if confirmed_alarm else "Nominal",
        }


async def run_zenon_opcua_loop(
    endpoint_url: str,
    processor: OnlineStreamProcessor,
    node_map: Dict[str, str],
    output_nodes: Dict[str, str],
    poll_interval_s: float = 3.0,
) -> None:
    """
    Reference async OPC UA client loop using `asyncua` (install via `uv add asyncua`).
    Reads process nodes from zenon OPC UA Server and writes PdM outputs back to zenon.
    """
    from asyncua import Client, ua  # type: ignore

    async with Client(url=endpoint_url) as client:
        input_nodes = {
            var_name: client.get_node(node_id)
            for var_name, node_id in node_map.items()
        }
        state_node = client.get_node(output_nodes["state_node"])
        score_node = client.get_node(output_nodes["score_node"])
        alarm_node = client.get_node(output_nodes["alarm_node"])
        cause_node = client.get_node(output_nodes["cause_node"])

        while True:
            live_vals: Dict[str, float] = {}
            for var_name, node in input_nodes.items():
                live_vals[var_name] = float(await node.read_value())
            state_val = int(await state_node.read_value())

            result = processor.step(live_vals, state_current=state_val)

            # Write feedback variables back to zenon for HMI visualization
            await score_node.write_value(
                ua.DataValue(ua.Variant(result["anomaly_score"], ua.VariantType.Double))
            )
            await alarm_node.write_value(
                ua.DataValue(
                    ua.Variant(result["early_warning_alarm"], ua.VariantType.Boolean)
                )
            )
            await cause_node.write_value(
                ua.DataValue(
                    ua.Variant(result["top_contributing_var"], ua.VariantType.String)
                )
            )
            await asyncio.sleep(poll_interval_s)

