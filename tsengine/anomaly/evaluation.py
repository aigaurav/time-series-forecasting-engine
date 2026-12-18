"""Event-level evaluation of anomaly detectors against labelled anomaly windows.

Labels (e.g. from the Numenta Anomaly Benchmark) are *windows* around each real incident,
so point-wise precision is meaningless. We score at the event level instead:

* **recall**     share of labelled windows hit by at least one detection;
* **precision**  share of detected events (flags merged with ``max_gap``) that overlap a
                 labelled window;
* **F1**         their harmonic mean.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from tsengine.anomaly.detectors import AnomalyResult, flags_to_events


class AnomalyEvaluator:
    def __init__(
        self,
        label_windows: Sequence[tuple[str | pd.Timestamp, str | pd.Timestamp]],
        max_gap: int = 6,
    ) -> None:
        self.label_windows = [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in label_windows]
        self.max_gap = max_gap

    def label_series(self, index: pd.DatetimeIndex) -> pd.Series:
        lab = pd.Series(False, index=index, name="label")
        for s, e in self.label_windows:
            lab[(index >= s) & (index <= e)] = True
        return lab

    def evaluate(self, result: AnomalyResult | pd.Series, start=None) -> dict:
        """Score detections; ``start`` ignores windows/events before a burn-in timestamp."""
        flags = result.flags if isinstance(result, AnomalyResult) else result
        scores = result.scores if isinstance(result, AnomalyResult) else None
        windows = self.label_windows
        if start is not None:
            start = pd.Timestamp(start)
            flags = flags[flags.index >= start]
            windows = [(s, e) for s, e in windows if e >= start]
        events = flags_to_events(flags, scores, max_gap=self.max_gap)

        def overlaps(ev) -> bool:
            return any(ev.start <= e and ev.end >= s for s, e in windows)

        tp_events = sum(overlaps(ev) for ev in events.itertuples()) if len(events) else 0
        hit = [
            any(ev.start <= e and ev.end >= s for ev in events.itertuples())
            if len(events)
            else False
            for s, e in windows
        ]
        n_events = len(events)
        precision = tp_events / n_events if n_events else 0.0
        recall = sum(hit) / len(windows) if windows else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        return {
            "detector": result.detector if isinstance(result, AnomalyResult) else "flags",
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "windows_detected": f"{sum(hit)}/{len(windows)}",
            "n_events": n_events,
            "false_events": n_events - tp_events,
            "flagged_points": int(flags.sum()),
        }

    def compare(self, results: Sequence[AnomalyResult], start=None) -> pd.DataFrame:
        return (
            pd.DataFrame([self.evaluate(r, start=start) for r in results])
            .set_index("detector")
            .sort_values("f1", ascending=False)
        )
