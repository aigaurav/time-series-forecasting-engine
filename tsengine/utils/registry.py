"""A tiny generic registry so components can be created by name from YAML configs / the CLI."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Maps short names (``"xgboost"``) to classes; populated with a decorator.

    >>> MODELS = Registry("model")
    >>> @MODELS.register("naive")
    ... class Naive: ...
    >>> MODELS.create("naive")  # doctest: +ELLIPSIS
    <...Naive object at ...>
    """

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        key = name.lower()

        def decorator(cls: type[T]) -> type[T]:
            if key in self._items and self._items[key] is not cls:
                raise KeyError(f"{self.kind} {name!r} is already registered.")
            self._items[key] = cls
            cls.registry_name = key  # type: ignore[attr-defined]
            return cls

        return decorator

    def get(self, name: str) -> type[T]:
        try:
            return self._items[name.lower()]
        except KeyError:
            raise KeyError(
                f"Unknown {self.kind} {name!r}. Available: {', '.join(self.names())}"
            ) from None

    def create(self, name: str, **params: Any) -> T:
        return self.get(name)(**params)

    def names(self) -> list[str]:
        return sorted(self._items)

    def items(self):
        return sorted(self._items.items())

    def __contains__(self, name: str) -> bool:
        return name.lower() in self._items

    def __len__(self) -> int:
        return len(self._items)
