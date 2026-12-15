"""
Battery current profiles.
"""

from dataclasses import dataclass
import numpy as np
from pathlib import Path
from typing import Protocol


class CurrentProfile(Protocol):
    """
    Definition of interface for battery current profiles.
    """

    def __call__(self, time: float) -> float:
        ...


@dataclass(slots=True)
class ConstantCurrent:
    """
    Definition of constant battery current profile.

    Parameters
    ----------
    current:
        Constant battery current.
    """

    current: float

    def __call__(self, time: float) -> float:
        return self.current


@dataclass
class FileCurrent:
    """
    Definition of time-dependent battery current profile loaded from a CSV file.

    Parameters
    ----------
    time:
        Simulation time.
    current:
        Battery current.
    """

    time: np.ndarray
    current: np.ndarray

    @classmethod
    def from_file(cls, path: str | Path) -> "FileCurrent":
        data = np.loadtxt(path, delimiter=",", skiprows=1)

        return cls(time=data[:, 0], current=data[:, 1])

    def __call__(self, time: float) -> float:
        cycle_length = self.time[-1] - self.time[0]
        profile_time = self.time[0] + (time - self.time[0]) % cycle_length

        return float(np.interp(profile_time, self.time, self.current))


@dataclass(slots=True)
class SquareWaveCurrent:
    """
    Definition of periodic rectangular battery current profile.

    Parameters
    ----------
    amplitude:
        Peak-to-peak battery current amplitude.
    offset:
        Battery current offset.
    period:
        Period duration.
    duty_cycle:
        Duty cycle (0% - 100%).
    """

    amplitude: float
    offset: float = 0.0
    period: float = 3600.0
    duty_cycle: float = 50.0

    def __call__(self, time: float) -> float:
        phase = time % self.period

        if phase < self.period * self.duty_cycle / 100.0:
            return self.offset + 0.5 * self.amplitude

        return self.offset - 0.5 * self.amplitude