"""All forecasters. Importing this package registers every model in :data:`MODELS`."""

from tsengine.models.base import MODELS, BaseForecaster, create_model, list_models
from tsengine.models.baselines import (
    DriftForecaster,
    MovingAverageForecaster,
    NaiveForecaster,
    SeasonalAverageForecaster,
    SeasonalNaiveForecaster,
)
from tsengine.models.ensemble import ConformalForecaster, EnsembleForecaster
from tsengine.models.ml import (
    LightGBMForecaster,
    MLForecaster,
    RandomForestForecaster,
    RidgeForecaster,
    SklearnForecaster,
    XGBoostForecaster,
)
from tsengine.models.statistical import ARIMAForecaster, HoltWintersForecaster, ThetaForecaster

__all__ = [
    "MODELS",
    "ARIMAForecaster",
    "BaseForecaster",
    "ConformalForecaster",
    "DriftForecaster",
    "EnsembleForecaster",
    "HoltWintersForecaster",
    "LightGBMForecaster",
    "MLForecaster",
    "MovingAverageForecaster",
    "NaiveForecaster",
    "RandomForestForecaster",
    "RidgeForecaster",
    "SeasonalAverageForecaster",
    "SeasonalNaiveForecaster",
    "SklearnForecaster",
    "ThetaForecaster",
    "XGBoostForecaster",
    "create_model",
    "list_models",
]
