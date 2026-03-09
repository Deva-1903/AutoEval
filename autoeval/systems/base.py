from __future__ import annotations

from abc import ABC, abstractmethod


class Retriever(ABC):
    name: str

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[str]:
        raise NotImplementedError
