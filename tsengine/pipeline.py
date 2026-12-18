"""End-to-end orchestration: load -> impute -> backtest -> final forecast -> anomalies -> report.

:class:`ForecastingPipeline` wires the independent components together purely through
their abstract interfaces, so every stage is swappable from the YAML config without code
changes. Each stage writes its artefacts (CSV tables, PNG figures, the fitted model) to
``output_dir`` and the run ends with a Markdown ``report.md``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from tsengine.anomaly import AnomalyEvaluator, AnomalyResult
from tsengine.backtesting import ModelBenchmark
from tsengine.config import PipelineConfig, build_component
from tsengine.models import ConformalForecaster, MLForecaster
from tsengine.preprocessing import IMPUTERS, ImputationBenchmark
from tsengine.reporting import (
    df_to_markdown,
    plot_anomalies,
    plot_backtest,
    plot_error_by_step,
    plot_feature_importance,
    plot_forecast,
    plot_imputation,
    plot_imputation_benchmark,
    plot_leaderboard,
)
from tsengine.utils.validation import steps_per_period


@dataclass
class PipelineResult:
    series: pd.Series
    leaderboard: pd.DataFrame | None = None
    forecast: pd.DataFrame | None = None
    imputation: pd.DataFrame | None = None
    anomaly_metrics: pd.DataFrame | None = None
    anomaly_results: dict[str, AnomalyResult] = field(default_factory=dict)
    output_dir: Path | None = None
    timings: dict[str, float] = field(default_factory=dict)


class ForecastingPipeline:
    def __init__(self, config: PipelineConfig, verbose: bool = True) -> None:
        self.config = config
        self.verbose = verbose
        self.out = Path(config.output_dir)
        self._md: list[str] = []

    @classmethod
    def from_yaml(cls, path: str | Path, **kwargs) -> ForecastingPipeline:
        return cls(PipelineConfig.from_yaml(path), **kwargs)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    # ================================================================ stages
    def load(self) -> tuple[pd.Series, list | None]:
        loader = self.config.build_loader()
        y = loader.load()
        if self.config.max_points:
            y = y.iloc[-self.config.max_points :]
        labels = loader.labels()
        self._log(
            f"Loaded {self.config.dataset['name']}: {len(y):,} points, "
            f"{y.index[0]} -> {y.index[-1]}, freq={y.index.freqstr}, missing={int(y.isna().sum())}"
        )
        return y, labels

    def benchmark_imputers(self, y: pd.Series) -> pd.DataFrame:
        cfg = self.config.imputation_benchmark
        imputers = {}
        for spec in cfg.imputers:
            if isinstance(spec, str):
                label, imp = spec, build_component(IMPUTERS, spec)
            else:
                spec = dict(spec)
                label = spec.pop("label", spec["name"])
                imp = build_component(IMPUTERS, spec)
            imputers[label] = imp
        bench = ImputationBenchmark(imputers, tuple(cfg.gap_lengths), cfg.n_gaps)
        res = bench.run(y)
        res.to_csv(self.out / "imputation_benchmark.csv", index=False)
        pivot = bench.pivot(res, "mae")
        plot_imputation_benchmark(pivot, path=self.out / "figures" / "imputation_benchmark.png")
        self._md += [
            "## Imputation benchmark",
            f"MAE when {cfg.n_gaps} random gaps of each length are hidden and reconstructed "
            "(columns = gap length in steps).",
            "",
            df_to_markdown(pivot),
            "",
        ]
        return res

    def impute(self, y: pd.Series) -> pd.Series:
        imputer = self.config.build_imputer()
        n_missing = int(y.isna().sum())
        if not n_missing:
            return y
        if imputer is None:
            raise ValueError(f"Series has {n_missing} missing values but no imputer is configured.")
        y_filled = imputer.fit(y).transform(y)
        self._log(f"Imputed {imputer.n_imputed_} missing values with {imputer!r}")
        # show the longest real gap with some context
        na = y.isna()
        runs = (na != na.shift()).cumsum()[na]
        longest = runs.value_counts().idxmax()
        gap_idx = runs[runs == longest].index
        steps = steps_per_period(y.index.freq, "1D")
        lo = y.index.get_loc(gap_idx[0]) - 2 * steps
        hi = y.index.get_loc(gap_idx[-1]) + 2 * steps
        window = slice(max(lo, 0), min(hi, len(y)))
        plot_imputation(
            y.iloc[window],
            {type(imputer).__name__: y_filled.iloc[window]},
            title=f"Longest real gap ({len(gap_idx)} steps) filled by {type(imputer).__name__}",
            path=self.out / "figures" / "imputation_example.png",
        )
        self._md += [
            "## Missing data",
            f"{n_missing} missing points ({n_missing / len(y):.2%}) filled with `{imputer!r}`.",
            "",
            "![imputation](figures/imputation_example.png)",
            "",
        ]
        return y_filled

    def backtest(self, y: pd.Series) -> tuple[pd.DataFrame, ModelBenchmark]:
        bt = self.config.backtest
        splitter = bt.build_splitter()
        models = self.config.build_models()
        folds = splitter.describe(y)
        self._log(
            f"Backtesting {len(models)} models on {len(folds)} folds "
            f"({folds.test_start.iloc[0]} -> {folds.test_end.iloc[-1]})"
        )
        bench = ModelBenchmark(
            models,
            splitter,
            bt.metrics,
            bt.refit,
            bt.rank_by,
            bt.season_length,
            verbose=self.verbose,
        )
        board = bench.run(y)
        board.to_csv(self.out / "leaderboard.csv")
        folds.to_csv(self.out / "folds.csv")
        pd.concat({n: r.forecasts for n, r in bench.results.items()}, names=["model"]).to_csv(
            self.out / "backtest_forecasts.csv.gz", compression="gzip"
        )

        figs = self.out / "figures"
        plot_leaderboard(board, bt.rank_by, path=figs / "leaderboard.png")
        top = list(board.index[:3])
        preds = bench.predictions()[top]
        last_week = preds.index.max() - pd.Timedelta(days=7)
        plot_backtest(
            y,
            preds[preds.index > last_week],
            title="Out-of-sample forecasts, last 7 days of backtest",
            path=figs / "backtest_last_week.png",
        )
        plot_error_by_step(
            {n: bench.results[n].metrics_by_step()["mae"] for n in top},
            freq_label=y.index.freqstr,
            path=figs / "error_by_horizon.png",
        )

        cols = [c for c in [*bt.metrics, "fit_seconds"] if c in board.columns]
        self._md += [
            "## Backtest leaderboard",
            f"{len(folds)} walk-forward folds, horizon {splitter.horizon} steps, "
            f"`{type(splitter).__name__}`, refit={bt.refit}. Metrics are means over folds; "
            "MASE < 1 beats a seasonal-naive forecast (one-day season).",
            "",
            df_to_markdown(board[cols]),
            "",
            "![leaderboard](figures/leaderboard.png)",
            "",
            "![backtest](figures/backtest_last_week.png)",
            "",
            "![horizon](figures/error_by_horizon.png)",
            "",
        ]
        return board, bench

    def final_forecast(self, y: pd.Series, board: pd.DataFrame | None) -> pd.DataFrame:
        ff = self.config.final_forecast
        label = board.index[0] if ff.model == "best" and board is not None else ff.model
        model = self.config.build_models()[label]
        t0 = time.perf_counter()
        if ff.coverage:
            wrapped = ConformalForecaster(
                model,
                horizon=ff.horizon,
                coverage=ff.coverage,
                n_calibration_folds=ff.n_calibration_folds,
            ).fit(y)
            fc = wrapped.predict_interval(ff.horizon)
            fitted = wrapped.model_
            wrapped.save(self.out / "model.joblib")
        else:
            fitted = model.fit(y)
            fc = fitted.predict(ff.horizon).to_frame("y_pred")
            fitted.save(self.out / "model.joblib")
        self._log(f"Final model {label!r} fitted in {time.perf_counter() - t0:.1f}s")
        fc.index.name = "timestamp"
        fc.to_csv(self.out / "forecast.csv")
        history = y.iloc[-4 * ff.horizon :]
        plot_forecast(
            history,
            fc["y_pred"].rename(label),
            interval=fc if "lower" in fc else None,
            title=f"{ff.horizon}-step forecast - {label}"
            + (f" with {ff.coverage:.0%} conformal interval" if ff.coverage else ""),
            path=self.out / "figures" / "forecast.png",
        )
        self._md += [
            "## Final forecast",
            f"Model `{label}` refitted on all data; "
            f"{ff.horizon}-step forecast saved to `forecast.csv`, model to `model.joblib`.",
            "",
            "![forecast](figures/forecast.png)",
            "",
        ]
        if isinstance(fitted, MLForecaster):
            plot_feature_importance(
                fitted.feature_importances_,
                title=f"Feature importance - {label}",
                path=self.out / "figures" / "feature_importance.png",
            )
            self._md += ["![importance](figures/feature_importance.png)", ""]
        return fc

    def detect_anomalies(self, y: pd.Series, labels) -> tuple[pd.DataFrame | None, dict]:
        cfg = self.config.anomaly
        results = {}
        for label, det in self.config.build_detectors().items():
            t0 = time.perf_counter()
            res = det.fit_detect(y)
            res.detector = label
            results[label] = res
            self._log(
                f"Detector {label!r}: {int(res.flags.sum())} flagged points "
                f"({time.perf_counter() - t0:.1f}s)"
            )
            res.events(cfg.max_gap).to_csv(self.out / f"anomaly_events_{label}.csv", index=False)
            plot_anomalies(
                res,
                labels,
                title=f"Anomaly detection - {label}",
                path=self.out / "figures" / f"anomalies_{label}.png",
            )
        metrics = None
        self._md += ["## Anomaly detection"]
        if cfg.evaluate and labels:
            start = y.index[cfg.burn_in] if cfg.burn_in else None
            metrics = AnomalyEvaluator(labels, max_gap=cfg.max_gap).compare(
                list(results.values()), start=start
            )
            metrics.to_csv(self.out / "anomaly_metrics.csv")
            self._md += [
                f"Event-level scores against {len(labels)} labelled windows "
                f"(burn-in {cfg.burn_in} steps excluded; flags within {cfg.max_gap} steps merged "
                "into one event).",
                "",
                df_to_markdown(metrics),
                "",
            ]
        for label in results:
            self._md += [f"![{label}](figures/anomalies_{label}.png)", ""]
        return metrics, results

    # ================================================================== run
    def run(self) -> PipelineResult:
        cfg = self.config
        (self.out / "figures").mkdir(parents=True, exist_ok=True)
        self._md = [f"# Run report: {cfg.name}", ""]
        timings: dict[str, float] = {}

        t = time.perf_counter()
        y_raw, labels = self.load()
        self._md += [
            "## Data",
            f"`{cfg.dataset['name']}`: {len(y_raw):,} observations, "
            f"{y_raw.index[0]} to {y_raw.index[-1]}, frequency `{y_raw.index.freqstr}`, "
            f"{int(y_raw.isna().sum())} missing.",
            "",
        ]
        result = PipelineResult(series=y_raw, output_dir=self.out)
        if cfg.imputation_benchmark:
            result.imputation = self.benchmark_imputers(y_raw)
        y = self.impute(y_raw)
        result.series = y
        timings["data"] = time.perf_counter() - t

        board = None
        if cfg.models:
            t = time.perf_counter()
            board, _ = self.backtest(y)
            result.leaderboard = board
            timings["backtest"] = time.perf_counter() - t
        if cfg.final_forecast:
            t = time.perf_counter()
            result.forecast = self.final_forecast(y, board)
            timings["final_forecast"] = time.perf_counter() - t
        if cfg.anomaly and cfg.anomaly.detectors:
            t = time.perf_counter()
            result.anomaly_metrics, result.anomaly_results = self.detect_anomalies(y, labels)
            timings["anomaly"] = time.perf_counter() - t

        result.timings = timings
        self._md += [
            "## Run time",
            "",
            df_to_markdown(pd.Series(timings, name="seconds").to_frame()),
            "",
        ]
        (self.out / "report.md").write_text("\n".join(self._md))
        (self.out / "timings.json").write_text(json.dumps(timings, indent=2))
        self._log(f"Report written to {self.out / 'report.md'}")
        return result
