"""YAML experiment configuration and name-based component construction.

A component is written as ``{name: <registered name>, params: {...}}``. Parameters that
are themselves components (``forecaster``, ``forecasters``, ``detectors``) are built
recursively, so an ensemble or a forecast-residual detector can be declared in YAML::

    lgbm_residual:
      name: forecast_residual
      params:
        forecaster: {name: lightgbm, params: {model_params: {n_estimators: 200}}}
        horizon: 48
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from tsengine.anomaly import DETECTORS
from tsengine.data import DATASETS
from tsengine.models import MODELS
from tsengine.preprocessing import IMPUTERS, SPLITTERS

_NESTED = {
    "forecaster": MODELS,
    "forecasters": MODELS,
    "detector": DETECTORS,
    "detectors": DETECTORS,
}


def _resolve(value: Any, registry) -> Any:
    if isinstance(value, str) or (isinstance(value, dict) and "name" in value):
        return build_component(registry, value)
    if isinstance(value, list):
        return [_resolve(v, registry) for v in value]
    return value


def build_component(registry, spec: dict | str):
    """``{"name": "xgboost", "params": {...}}`` (or just ``"xgboost"``) -> instance."""
    if isinstance(spec, str):
        spec = {"name": spec}
    unknown = set(spec) - {"name", "params"}
    if unknown:
        raise ValueError(f"Unexpected keys {sorted(unknown)} in component spec {spec}.")
    params = dict(spec.get("params") or {})
    for key, reg in _NESTED.items():
        if key in params:
            params[key] = _resolve(params[key], reg)
    if isinstance(params.get("order"), list):  # YAML has no tuples (ARIMA order)
        params["order"] = tuple(params["order"])
    return registry.create(spec["name"], **params)


@dataclass
class BacktestConfig:
    splitter: str = "expanding"
    params: dict[str, Any] = field(default_factory=dict)
    refit: bool | int = True
    metrics: list[str] = field(default_factory=lambda: ["mae", "rmse", "smape", "mase"])
    rank_by: str = "mase"
    season_length: int | None = None

    def build_splitter(self):
        return SPLITTERS.create(self.splitter, **self.params)


@dataclass
class FinalForecastConfig:
    model: str = "best"
    horizon: int = 48
    coverage: float | None = 0.9
    n_calibration_folds: int = 20


@dataclass
class ImputationBenchmarkConfig:
    imputers: list[Any] = field(
        default_factory=lambda: ["ffill", "linear", "rolling", "seasonal", "stl"]
    )
    gap_lengths: list[int] = field(default_factory=lambda: [1, 6, 24, 72])
    n_gaps: int = 30


@dataclass
class AnomalyConfig:
    detectors: dict[str, Any] = field(default_factory=dict)
    evaluate: bool = True
    burn_in: int = 0
    max_gap: int = 6


@dataclass
class PipelineConfig:
    name: str
    dataset: dict[str, Any]
    models: dict[str, Any]
    output_dir: str = "reports/run"
    imputer: dict[str, Any] | None = None
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    final_forecast: FinalForecastConfig | None = field(default_factory=FinalForecastConfig)
    imputation_benchmark: ImputationBenchmarkConfig | None = None
    anomaly: AnomalyConfig | None = None
    max_points: int | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PipelineConfig:
        raw = dict(raw)
        for key in ("name", "dataset", "models"):
            if key not in raw:
                raise ValueError(f"Config is missing required key {key!r}.")
        known = set(cls.__dataclass_fields__)
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        if isinstance(raw["dataset"], str):
            raw["dataset"] = {"name": raw["dataset"]}
        raw["backtest"] = BacktestConfig(**(raw.get("backtest") or {}))
        if "final_forecast" in raw:
            ff = raw["final_forecast"]
            raw["final_forecast"] = FinalForecastConfig(**ff) if ff else None
        if raw.get("imputation_benchmark") is not None:
            raw["imputation_benchmark"] = ImputationBenchmarkConfig(
                **(raw["imputation_benchmark"] or {})
            )
        if raw.get("anomaly") is not None:
            raw["anomaly"] = AnomalyConfig(**raw["anomaly"])
        return cls(**raw)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        with open(path) as fh:
            return cls.from_dict(yaml.safe_load(fh))

    # ------------------------------------------------------------ builders
    def build_loader(self):
        return build_component(DATASETS, self.dataset)

    def build_imputer(self):
        return build_component(IMPUTERS, self.imputer) if self.imputer else None

    def build_models(self) -> dict:
        return {label: build_component(MODELS, spec) for label, spec in self.models.items()}

    def build_detectors(self) -> dict:
        if not self.anomaly:
            return {}
        return {
            label: build_component(DETECTORS, spec)
            for label, spec in self.anomaly.detectors.items()
        }
