"""Command-line interface: ``tsengine --help``."""

from __future__ import annotations

import warnings
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help="Object-oriented time-series forecasting engine.")
warnings.filterwarnings("ignore", category=UserWarning)


def _load(dataset: str, imputer: str):
    from tsengine.data import load_dataset
    from tsengine.preprocessing import IMPUTERS

    y = load_dataset(dataset)
    if y.isna().any():
        typer.echo(f"Filling {int(y.isna().sum())} missing values with '{imputer}' imputer")
        y = IMPUTERS.create(imputer).fit_transform(y)
    return y


@app.command()
def run(config: Path = typer.Argument(..., exists=True, help="YAML experiment config.")):
    """Run a full pipeline (backtest, final forecast, anomalies, report) from a config."""
    from tsengine.pipeline import ForecastingPipeline

    result = ForecastingPipeline.from_yaml(config).run()
    if result.leaderboard is not None:
        typer.echo("\n" + result.leaderboard.round(3).to_string())
    if result.anomaly_metrics is not None:
        typer.echo("\n" + result.anomaly_metrics.round(3).to_string())


@app.command()
def models():
    """List registered forecasters."""
    from tsengine.models import MODELS

    for name, cls in MODELS.items():
        doc = (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else ""
        typer.echo(f"{name:18s} {doc}")


@app.command()
def detectors():
    """List registered anomaly detectors."""
    from tsengine.anomaly import DETECTORS

    for name, cls in DETECTORS.items():
        doc = (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else ""
        typer.echo(f"{name:18s} {doc}")


@app.command()
def datasets():
    """List bundled datasets."""
    from tsengine.data import DATASETS

    for name, cls in DATASETS.items():
        doc = (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else ""
        typer.echo(f"{name:20s} {doc}")


@app.command()
def download(names: list[str] = typer.Argument(None, help="Datasets (default: all remote ones).")):
    """Download and cache datasets into ./data (or $TSENGINE_DATA_DIR)."""
    from tsengine.data import get_loader

    for name in names or ["nyc_taxi", "machine_temperature", "household_power"]:
        y = get_loader(name).load()
        typer.echo(f"{name}: {len(y):,} points, {y.index[0]} -> {y.index[-1]}")


@app.command()
def backtest(
    dataset: str = typer.Option("nyc_taxi", help="Registered dataset name."),
    model: list[str] = typer.Option(["seasonal_naive", "xgboost"], help="Model name (repeatable)."),
    horizon: int = typer.Option(48, help="Steps to forecast per fold."),
    folds: int = typer.Option(10, help="Number of walk-forward folds."),
    step: int = typer.Option(None, help="Steps between fold origins (default = horizon)."),
    imputer: str = typer.Option("seasonal", help="Imputer for missing values."),
    output: Path = typer.Option(None, help="Write the leaderboard CSV here."),
):
    """Backtest one or more models and print a leaderboard."""
    from tsengine.backtesting import ModelBenchmark
    from tsengine.models import create_model
    from tsengine.preprocessing import ExpandingWindowSplitter

    y = _load(dataset, imputer)
    step = step or horizon
    initial = len(y) - horizon - step * (folds - 1)
    splitter = ExpandingWindowSplitter(initial, horizon, step=step)
    board = ModelBenchmark({m: create_model(m) for m in model}, splitter, verbose=True).run(y)
    typer.echo("\n" + board.round(3).to_string())
    if output:
        board.to_csv(output)


@app.command()
def forecast(
    dataset: str = typer.Option("nyc_taxi"),
    model: str = typer.Option("xgboost"),
    horizon: int = typer.Option(48),
    coverage: float = typer.Option(0.9, help="Conformal interval coverage (0 disables)."),
    imputer: str = typer.Option("seasonal"),
    output: Path = typer.Option(Path("forecast.csv")),
    plot: Path = typer.Option(None, help="Optional PNG of the forecast."),
):
    """Fit a model on the full dataset and forecast the future."""
    from tsengine.models import ConformalForecaster, create_model
    from tsengine.reporting import plot_forecast

    y = _load(dataset, imputer)
    base = create_model(model)
    if coverage:
        fc = (
            ConformalForecaster(base, horizon=horizon, coverage=coverage)
            .fit(y)
            .predict_interval(horizon)
        )
    else:
        fc = base.fit(y).predict(horizon).to_frame("y_pred")
    fc.index.name = "timestamp"
    fc.to_csv(output)
    typer.echo(fc.head(10).round(2).to_string())
    typer.echo(f"... {len(fc)} rows written to {output}")
    if plot:
        plot_forecast(
            y.iloc[-4 * horizon :],
            fc["y_pred"].rename(model),
            interval=fc if "lower" in fc else None,
            title=f"{model} forecast",
            path=plot,
        )


@app.command()
def detect(
    dataset: str = typer.Option("nyc_taxi"),
    detector: str = typer.Option("isolation_forest"),
    threshold: float = typer.Option(4.0),
    smoothing: int = typer.Option(12, help="Score smoothing window (steps)."),
    imputer: str = typer.Option("seasonal"),
    output: Path = typer.Option(Path("anomalies.csv")),
):
    """Detect anomalies and (for labelled datasets) score them against the labels."""
    from tsengine.anomaly import DETECTORS, AnomalyEvaluator
    from tsengine.data import get_loader
    from tsengine.models import LightGBMForecaster

    y = _load(dataset, imputer)
    params = {"threshold": threshold, "smoothing": smoothing}
    if detector == "forecast_residual":
        params["forecaster"] = LightGBMForecaster(model_params={"n_estimators": 200})
    res = DETECTORS.create(detector, **params).fit_detect(y)
    events = res.events(max_gap=smoothing)
    events.to_csv(output, index=False)
    typer.echo(events.to_string())
    labels = get_loader(dataset).labels()
    if labels:
        typer.echo(AnomalyEvaluator(labels, max_gap=smoothing).evaluate(res))


if __name__ == "__main__":
    app()
