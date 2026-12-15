"""
Battery pack model parameters.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BatteryPackParameters:
    """
    Defines series-parallel configuration of a battery pack.

    Parameters
    ----------
    num_batteries_series:
        Number of batteries in series per parallel string.
    num_batteries_parallel:
        Number of parallel strings in battery pack.
    """

    num_batteries_series: int
    num_batteries_parallel: int

    def __post_init__(self) -> None:
        if (
                isinstance(self.num_batteries_series, bool)
                or not isinstance(self.num_batteries_series, int)
                or self.num_batteries_series < 1
        ):
            raise ValueError("num_batteries_series must be an integer >= 1.")

        if (
                isinstance(self.num_batteries_parallel, bool)
                or not isinstance(self.num_batteries_parallel, int)
                or self.num_batteries_parallel < 1
        ):
            raise ValueError("num_batteries_parallel must be an integer >= 1.")


    @property
    def num_batteries(self) -> int:
        return self.num_batteries_series * self.num_batteries_parallel