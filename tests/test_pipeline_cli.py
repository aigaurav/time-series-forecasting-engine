from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from tsengine.cli import app
from tsengine.config import PipelineConfig, build_component
from tsengine.data import DATASETS, CSVLoader, SyntheticLoader, load_dataset
from tsengine.models import MODELS, EnsembleForecaster, XGBoostForecaster
from tsengine.pipeline import ForecastingPipeline

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path, **overrides):
    cfg = {
        "name": "test",
        "output_dir": str(tmp_path / "out"),
        "dataset": {
            "name": "synthetic",
            "params": {"n_periods": 1200, "missing_fraction": 0.02, "seed": 4},
        },
        "imputer": {"name": "seasonal", "params": {"seasonality": "daily"}},
        "imputation_benchmark": {
            "imputers": ["ffill", {"name": "linear", "label": "lin"}],
            "gap_lengths": [1, 6],
            "n_gaps": 5,
        },
        "backtest": {
            "splitter": "expanding",
            "params": {"initial_train_size": 1000, "horizon": 24, "step": 48, "n_folds": 3},
        },
        "models": {
            "snaive": {"name": "seasonal_naive", "params": {"season_length": 24}},
            "xgb": {
                "name": "xgboost",
                "params": {"lags": [1, 24, 168], "model_params": {"n_estimators": 30}},
            },
        },
        "final_forecast": {
            "model": "best",
            "horizon": 24,
            "coverage": 0.8,
            "n_calibration_folds": 4,
        },
        "anomaly": {"detectors": {"stl": {"name": "stl", "params": {"period": 24}}}},
    }
    cfg.update(overrides)
    return cfg


def test_build_component_nested():
    ens = build_component(
        MODELS, {"name": "ensemble", "params": {"forecasters": [{"name": "xgboost"}, "naive"]}}
    )
    assert isinstance(ens, EnsembleForecaster) and isinstance(ens.forecasters[0], XGBoostForecaster)
    assert type(ens.forecasters[1]).__name__ == "NaiveForecaster"
    arima = build_component(MODELS, {"name": "arima", "params": {"order": [1, 0, 0]}})
    assert arima.order == (1, 0, 0)
    with pytest.raises(ValueError):
        build_component(MODELS, {"name": "naive", "oops": 1})
    with pytest.raises(KeyError):
        build_component(MODELS, "no_such_model")


def test_config_validation(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        PipelineConfig.from_dict({"name": "x"})
    with pytest.raises(ValueError, match="Unknown"):
        PipelineConfig.from_dict({**_config(tmp_path), "typo": 1})


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")))
def test_shipped_configs_parse_and_build(path):
    cfg = PipelineConfig.from_yaml(path)
    cfg.build_models()
    cfg.build_detectors()
    cfg.build_imputer()
    cfg.build_loader()
    if cfg.models:
        cfg.backtest.build_splitter()


def test_pipeline_end_to_end(tmp_path):
    result = ForecastingPipeline(PipelineConfig.from_dict(_config(tmp_path)), verbose=False).run()
    out = tmp_path / "out"
    for name in [
        "report.md",
        "leaderboard.csv",
        "forecast.csv",
        "model.joblib",
        "imputation_benchmark.csv",
        "anomaly_events_stl.csv",
        "figures/leaderboard.png",
        "figures/forecast.png",
        "figures/imputation_example.png",
        "figures/anomalies_stl.png",
    ]:
        assert (out / name).exists(), name
    assert set(result.leaderboard.index) == {"snaive", "xgb"}
    assert (
        list(result.forecast.columns) == ["y_pred", "lower", "upper"] and len(result.forecast) == 24
    )
    assert result.series.isna().sum() == 0
    assert set(result.imputation.imputer) == {"ffill", "lin"}
    report = (out / "report.md").read_text()
    assert "Backtest leaderboard" in report and "Anomaly detection" in report


def test_pipeline_requires_imputer_for_gappy_data(tmp_path):
    cfg = _config(tmp_path, imputer=None, imputation_benchmark=None)
    with pytest.raises(ValueError, match="no imputer"):
        ForecastingPipeline(PipelineConfig.from_dict(cfg), verbose=False).run()


def test_csv_loader_and_registry(tmp_path):
    y = SyntheticLoader(n_periods=50).load()
    path = tmp_path / "s.csv"
    y.rename("value").rename_axis("timestamp").to_csv(path)
    loaded = CSVLoader(str(path)).load()
    pd.testing.assert_series_equal(loaded, y.rename("value"), check_freq=False)
    daily = CSVLoader(str(path), resample="D", agg="sum").load()
    assert daily.index.freqstr == "D"
    assert {"nyc_taxi", "household_power", "machine_temperature", "synthetic", "csv"} <= set(
        DATASETS.names()
    )
    assert len(load_dataset("synthetic", n_periods=30)) == 30


def test_synthetic_ground_truth():
    loader = SyntheticLoader(n_periods=500, missing_fraction=0.1, n_anomalies=5, seed=0)
    y = loader.load()
    assert y.isna().sum() == 50 and len(loader.anomaly_index_) == 5


def test_cli_commands(tmp_path):
    runner = CliRunner()
    res = runner.invoke(app, ["models"])
    assert res.exit_code == 0 and "xgboost" in res.output and "lightgbm" in res.output
    assert "isolation_forest" in runner.invoke(app, ["detectors"]).output
    assert "nyc_taxi" in runner.invoke(app, ["datasets"]).output
    cfg_path = tmp_path / "c.yaml"
    cfg = _config(tmp_path, final_forecast=None, imputation_benchmark=None, anomaly=None)
    cfg_path.write_text(yaml.safe_dump(cfg))
    res = runner.invoke(app, ["run", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert "snaive" in res.output


def test_cli_forecast_and_detect(tmp_path):
    runner = CliRunner()
    out = tmp_path / "fc.csv"
    res = runner.invoke(
        app,
        [
            "forecast",
            "--dataset",
            "synthetic",
            "--model",
            "seasonal_naive",
            "--horizon",
            "24",
            "--output",
            str(out),
            "--plot",
            str(tmp_path / "fc.png"),
        ],
    )
    assert res.exit_code == 0, res.output
    fc = pd.read_csv(out)
    assert list(fc.columns) == ["timestamp", "y_pred", "lower", "upper"] and len(fc) == 24
    assert (tmp_path / "fc.png").exists()
    res = runner.invoke(
        app,
        [
            "detect",
            "--dataset",
            "synthetic",
            "--detector",
            "stl",
            "--output",
            str(tmp_path / "a.csv"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "a.csv").exists()
