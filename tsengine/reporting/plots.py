"""Matplotlib figures for reports (static PNGs, light theme).

Colour roles follow one fixed categorical order (series identity is never colour-alone:
every multi-series figure carries a legend) and a reserved "critical" red that is only
used for detected anomalies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CRITICAL = "#d03b3b"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NEUTRAL_BAND = "#e1e0d9"

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 1.6,
    "font.size": 10,
}


def _finish(fig, path: str | Path | None):
    fig.tight_layout()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
    return fig


def _date_axis(ax):
    loc = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def plot_forecast(
    history: pd.Series,
    forecasts: Mapping[str, pd.Series] | pd.Series,
    actual: pd.Series | None = None,
    interval: pd.DataFrame | None = None,
    title: str = "Forecast",
    ylabel: str = "",
    path=None,
):
    """History + one or more forecasts (+ optional actuals and prediction interval)."""
    if isinstance(forecasts, pd.Series):
        forecasts = {forecasts.name or "forecast": forecasts}
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(history.index, history.values, color=SERIES[0], label="History")
        if actual is not None:
            ax.plot(actual.index, actual.values, color=SERIES[0], alpha=0.45, label="Actual")
        if interval is not None:
            ax.fill_between(
                interval.index,
                interval["lower"],
                interval["upper"],
                color=SERIES[1],
                alpha=0.15,
                linewidth=0,
                label="Prediction interval",
            )
        for i, (name, fc) in enumerate(forecasts.items()):
            ax.plot(fc.index, fc.values, color=SERIES[(i + 1) % len(SERIES)], label=name)
        ax.axvline(history.index[-1], color=AXIS, linewidth=1, linestyle="--")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        _date_axis(ax)
        ax.legend(loc="upper left", ncol=min(4, 2 + len(forecasts)))
        return _finish(fig, path)


def plot_backtest(
    y: pd.Series,
    predictions: pd.DataFrame,
    title="Backtest: forecast vs actual",
    ylabel="",
    path=None,
):
    """Actual series vs the out-of-sample predictions of a few models."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 4))
        span = y.loc[predictions.index.min() : predictions.index.max()]
        ax.plot(span.index, span.values, color=INK_2, linewidth=1.8, label="Actual")
        for i, col in enumerate(predictions.columns):
            ax.plot(
                predictions.index,
                predictions[col],
                color=SERIES[i % len(SERIES)],
                linewidth=1.3,
                label=col,
            )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        _date_axis(ax)
        ax.legend(loc="upper left", ncol=min(5, len(predictions.columns) + 1))
        return _finish(fig, path)


def plot_leaderboard(board: pd.DataFrame, metric: str = "mase", title=None, path=None):
    """Horizontal bars of one metric per model, best at the top, value labels at bar ends."""
    data = board[metric].sort_values(ascending=False)
    with plt.rc_context({**STYLE, "axes.grid.axis": "x"}):
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(data) + 1.2))
        ax.set_axisbelow(True)
        bars = ax.barh(data.index, data.values, color=SERIES[0], height=0.62, zorder=2)
        for bar, v in zip(bars, data.values, strict=True):
            ax.text(
                bar.get_width() + data.max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}",
                va="center",
                ha="left",
                fontsize=9,
                color=INK_2,
                zorder=4,
                bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.0},
            )
        if metric == "mase":
            ax.axvline(1.0, color=MUTED, linewidth=1, linestyle="--", zorder=1)
            ax.text(
                1.0, len(data) - 0.4, " seasonal-naive scale", color=MUTED, fontsize=8, va="bottom"
            )
        ax.set_xlabel(metric.upper())
        ax.set_title(title or f"Backtest leaderboard ({metric.upper()}, lower is better)")
        ax.set_xlim(0, data.max() * 1.18)
        return _finish(fig, path)


def plot_error_by_step(
    errors: Mapping[str, pd.Series], metric_label="MAE", freq_label="step", title=None, path=None
):
    """How error grows with the forecast horizon, one line per model."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4))
        for i, (name, s) in enumerate(errors.items()):
            ax.plot(s.index, s.values, color=SERIES[i % len(SERIES)], label=name)
        ax.set_xlabel(f"Forecast horizon ({freq_label}s ahead)")
        ax.set_ylabel(metric_label)
        ax.set_title(title or f"{metric_label} by forecast horizon")
        ax.legend(loc="upper left", ncol=2)
        return _finish(fig, path)


def plot_anomalies(
    result,
    label_windows: Sequence[tuple] | None = None,
    title: str | None = None,
    ylabel: str = "",
    path=None,
):
    """Series with detected anomalies (critical red) and labelled windows (grey bands)."""
    y = result.values
    flags = result.flags.reindex(y.index, fill_value=False).astype(bool)
    with plt.rc_context(STYLE):
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True, height_ratios=[3, 1.3])
        for k, (s, e) in enumerate(label_windows or []):
            for a in (ax, ax2):
                a.axvspan(
                    s,
                    e,
                    color=NEUTRAL_BAND,
                    alpha=0.8,
                    linewidth=0,
                    label="Labelled anomaly window" if (k == 0 and a is ax) else None,
                )
        ax.plot(y.index, y.values, color=SERIES[0], linewidth=0.8, label="Observed")
        ax.scatter(
            y.index[flags],
            y.values[flags],
            s=14,
            color=CRITICAL,
            zorder=3,
            label="Detected anomaly",
        )
        ax.set_ylabel(ylabel)
        ax.set_title(title or f"Anomaly detection - {result.detector}")
        ax.legend(loc="upper left", ncol=3)
        ax2.plot(result.scores.index, result.scores.values, color=INK_2, linewidth=0.8)
        ax2.axhline(result.threshold, color=CRITICAL, linewidth=1, linestyle="--")
        ax2.text(
            y.index[0],
            result.threshold,
            f" threshold {result.threshold:g}",
            color=CRITICAL,
            fontsize=8,
            va="bottom",
        )
        ax2.set_ylabel("Anomaly score")
        _date_axis(ax2)
        return _finish(fig, path)


def plot_feature_importance(
    importances: pd.Series, top: int = 15, title="Feature importance", path=None
):
    data = importances.head(top).iloc[::-1]
    with plt.rc_context({**STYLE, "axes.grid.axis": "x"}):
        fig, ax = plt.subplots(figsize=(8, 0.36 * len(data) + 1.2))
        ax.barh(data.index, data.values, color=SERIES[0], height=0.62)
        ax.set_title(title)
        ax.set_xlabel("Importance")
        return _finish(fig, path)


def plot_imputation(
    original: pd.Series, imputed: Mapping[str, pd.Series], title="Imputation", ylabel="", path=None
):
    """Observed values with each imputer's fill drawn only over the gaps."""
    gaps = original.isna()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(original.index, original.values, color=INK_2, linewidth=1.2, label="Observed")
        for i, (name, s) in enumerate(imputed.items()):
            ax.plot(
                s.index,
                s.where(
                    gaps | gaps.shift(1, fill_value=False) | gaps.shift(-1, fill_value=False)
                ).values,
                color=SERIES[i % len(SERIES)],
                linewidth=1.6,
                label=name,
            )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        _date_axis(ax)
        ax.legend(loc="upper left", ncol=min(5, len(imputed) + 1))
        return _finish(fig, path)


def plot_imputation_benchmark(pivot: pd.DataFrame, metric="MAE", title=None, path=None):
    """Error (y) vs gap length (x), one line per imputer."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4))
        for i, (name, row) in enumerate(pivot.iterrows()):
            ax.plot(
                row.index.astype(str),
                row.values,
                marker="o",
                markersize=5,
                color=SERIES[i % len(SERIES)],
                label=name,
            )
        ax.set_xlabel("Gap length (steps)")
        ax.set_ylabel(metric)
        ax.set_title(title or f"Imputation error by gap length ({metric}, lower is better)")
        ax.legend(loc="upper left", ncol=2)
        return _finish(fig, path)
