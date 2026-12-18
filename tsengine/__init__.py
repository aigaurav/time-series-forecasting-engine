"""tsengine - an object-oriented time-series forecasting engine.

Quick start::

    from tsengine.data import load_dataset
    from tsengine.models import XGBoostForecaster
    from tsengine.preprocessing import ExpandingWindowSplitter
    from tsengine.backtesting import Backtester

    y = load_dataset("nyc_taxi")
    result = Backtester(XGBoostForecaster(), ExpandingWindowSplitter(4000, horizon=48)).run(y)
    print(result.summary())
"""

__version__ = "1.0.0"

from tsengine.base import BaseEstimator, BaseTransformer, NotFittedError  # noqa: E402

__all__ = ["BaseEstimator", "BaseTransformer", "NotFittedError", "__version__"]
