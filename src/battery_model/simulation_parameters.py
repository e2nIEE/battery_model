"""
Battery simulation parameters.
"""

from dataclasses import dataclass

from .current_profiles import CurrentProfile, ConstantCurrent, FileCurrent
from .paths import CURRENT_PROFILE_DIR


CALENDAR_SIMULATION_TIME = 2.0 * 365 * 24 * 3600 # two years
CALENDAR_CASES_CONFIG = {
    # temperature: soc
    283.15: [0.2],
    293.15: [0.2, 0.3, 0.5, 0.6, 0.7, 0.9],
    303.15: [0.2, 0.3, 0.4, 0.5, 0.8, 0.9],
    318.15: [0.2, 0.3, 0.4, 0.5, 0.7, 0.8, 0.9],
    333.15: [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
}

# Cycle length in s
cycle_length_0_100_std = 30269.13316
cycle_length_0_100_rated = 14496.00473
cycle_length_75_100_rated = 5925.202298
cycle_length_0_25_rated = 5099.620256

CYCLING_CASES_CONFIG = {
    # temperature: soc, current_profile, simulation_time (#cycles * cycle length in s)
    283.15: [
        (0.25, "soc_0_25_rated.csv", 1418 * cycle_length_0_25_rated),
        (1.00, "soc_75_100_rated.csv",1888 * cycle_length_75_100_rated),
        (1.00, "soc_0_100_std.csv", 505 * cycle_length_0_100_std),
    ],
    298.15: [
        (0.25, "soc_0_25_rated.csv", 1191 * cycle_length_0_25_rated),
        (1.00, "soc_0_100_rated.csv",1155 * cycle_length_0_100_rated),
        (1.00, "soc_0_100_std.csv", 1010 * cycle_length_0_100_std),
    ],
    308.15: [
        (0.25, "soc_0_25_rated.csv", 2800 * cycle_length_0_25_rated),
        (1.00, "soc_75_100_rated.csv", 4444 * cycle_length_75_100_rated),
        (1.00, "soc_0_100_rated.csv", 1200 * cycle_length_0_100_rated),
        (1.00, "soc_0_100_std.csv", 500 * cycle_length_0_100_std),
    ],
    318.15: [
        (0.25, "soc_0_25_rated.csv", 2800 * cycle_length_0_25_rated),
        (1.00, "soc_75_100_rated.csv", 3473 * cycle_length_75_100_rated),
        (1.00, "soc_0_100_rated.csv", 700 * cycle_length_0_100_rated),
        (1.00, "soc_0_100_std.csv", 572 * cycle_length_0_100_std),
    ],
}


@dataclass(frozen=True)
class AgingCase:
    """
    Definition of aging experiment.

    Parameters
    ----------
    soc:
        State of charge.
    current_profile:
        Battery current profile.
    name:
        Name of aging experiment.
    ambient_temperature:
        Ambient temperature.
    """

    name: str
    ambient_temperature: float
    simulation_time: float
    current_profile: CurrentProfile
    soc: float


def create_calendar_cases() -> list[AgingCase]:
    """
    Sets calendar aging cases to simulate.

    Returns
    -------
    list[AgingCase]:
        List of calendar aging cases.
    """

    return [
        AgingCase(
            name=f"SOC = {soc * 100:.0f}%",
            ambient_temperature=temperature,
            simulation_time=CALENDAR_SIMULATION_TIME,
            current_profile=ConstantCurrent(0.0),
            soc=soc,
        )
        for temperature, socs in CALENDAR_CASES_CONFIG.items()
        for soc in socs
    ]


def create_cycling_cases() -> list[AgingCase]:
    """
    Sets cycling aging cases to simulate.

    Returns
    -------
    list[AgingCase]:
        List of cycling aging cases.
    """

    cases = []

    for temperature, profiles in CYCLING_CASES_CONFIG.items():
        for soc, filename, time in profiles:
            profile = FileCurrent.from_file(CURRENT_PROFILE_DIR / filename)

            cases.append(
                AgingCase(
                    name=_get_cycling_case_name(filename),
                    ambient_temperature=temperature,
                    simulation_time=time,
                    current_profile=profile,
                    soc=soc,
                )
            )

    return cases


def _get_cycling_case_name(filename: str) -> str:
    """
    Creates cycling aging case name.

    Parameters
    ----------
    filename:
        Name of battery current profile CSV file.

    Returns
    -------
    str:
        Name of cycling aging case.
    """

    names = {
        "soc_0_25_rated.csv": "SOC: 0 - 25% rated",
        "soc_75_100_rated.csv": "SOC: 75 - 100% rated",
        "soc_0_100_rated.csv": "SOC: 0 - 100% rated",
        "soc_0_100_std.csv": "SOC: 0 - 100% std",
    }

    return names[filename]