from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Target(ABC):
    name: str

    @abstractmethod
    def evaluate(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        raise NotImplementedError
