"""Root abstractions shared by every component of the engine.

Every model, imputer, feature, splitter and detector derives from :class:`BaseEstimator`,
which gives them a uniform, scikit-learn-like parameter protocol:

* ``get_params`` / ``set_params`` introspect the ``__init__`` signature, so a component's
  hyper-parameters are always exactly its constructor arguments;
* ``clone`` builds an unfitted copy with identical parameters (used by the backtester to
  refit a fresh model on every fold without leaking state between folds);
* ``is_fitted`` / ``check_is_fitted`` enforce the fit-before-use contract.
"""

from __future__ import annotations

import copy
import inspect
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


class NotFittedError(RuntimeError):
    """Raised when a component is used before ``fit`` has been called."""


def _clone_value(value: Any) -> Any:
    if isinstance(value, BaseEstimator):
        return value.clone()
    if isinstance(value, list):
        return [_clone_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_value(v) for v in value)
    if isinstance(value, dict):
        return {k: _clone_value(v) for k, v in value.items()}
    if hasattr(value, "get_params") and hasattr(value, "fit"):  # scikit-learn estimator
        from sklearn.base import clone as sk_clone

        return sk_clone(value)
    return copy.deepcopy(value)


class BaseEstimator(ABC):  # noqa: B024 - abstract by convention, concrete helpers only
    """Parameter introspection, cloning and fitted-state tracking."""

    _is_fitted: bool = False

    # ------------------------------------------------------------------ params
    @classmethod
    def _get_param_names(cls) -> list[str]:
        init = cls.__init__
        if init is object.__init__:
            return []
        params = inspect.signature(init).parameters.values()
        return [
            p.name
            for p in params
            if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        ]

    def get_params(self) -> dict[str, Any]:
        """Return the constructor arguments of this component."""
        return {name: getattr(self, name) for name in self._get_param_names()}

    def set_params(self, **params: Any) -> BaseEstimator:
        """Set constructor arguments in place (resets fitted state)."""
        valid = set(self._get_param_names())
        for key, value in params.items():
            if key not in valid:
                raise ValueError(
                    f"Invalid parameter {key!r} for {type(self).__name__}. "
                    f"Valid parameters: {sorted(valid)}"
                )
            setattr(self, key, value)
        self._is_fitted = False
        return self

    def clone(self) -> BaseEstimator:
        """Return a new, unfitted instance with deep-copied parameters."""
        params = {k: _clone_value(v) for k, v in self.get_params().items()}
        return type(self)(**params)

    # ------------------------------------------------------------ fitted state
    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise NotFittedError(
                f"{type(self).__name__} is not fitted yet. Call 'fit' before using it."
            )

    # ---------------------------------------------------------------- display
    def __repr__(self) -> str:
        sig = inspect.signature(type(self).__init__).parameters
        parts = []
        for name, value in self.get_params().items():
            default = sig[name].default if name in sig else inspect.Parameter.empty
            try:
                is_default = default is not inspect.Parameter.empty and value == default
            except Exception:  # noqa: BLE001 - e.g. numpy arrays
                is_default = False
            if not is_default:
                parts.append(f"{name}={value!r}")
        return f"{type(self).__name__}({', '.join(parts)})"


class BaseTransformer(BaseEstimator):
    """A component that learns from a series and transforms series."""

    def fit(self, y: pd.Series) -> BaseTransformer:
        self._fit(y)
        self._is_fitted = True
        return self

    def _fit(self, y: pd.Series) -> None:  # noqa: B027 - optional hook
        """Learn state from ``y``. Stateless transformers need not override."""

    @abstractmethod
    def transform(self, y: pd.Series) -> pd.Series:
        """Return a transformed copy of ``y``."""

    def fit_transform(self, y: pd.Series) -> pd.Series:
        return self.fit(y).transform(y)
