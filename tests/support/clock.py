"""A clock that advances only when the test moves it forward."""

from dataclasses import dataclass


@dataclass
class Clock:
    now: float = 1000.0

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def __call__(self) -> float:
        return self.now
