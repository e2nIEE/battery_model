from battery_model.current_profiles import ConstantCurrent, FileCurrent
from battery_model.simulation_parameters import (
    CALENDAR_SIMULATION_TIME,
    CALENDAR_CASES_CONFIG,
    CYCLING_CASES_CONFIG,
    create_calendar_cases,
    create_cycling_cases,
)


def test_create_calendar_cases_has_expected_structure():
    result = create_calendar_cases()

    expected_cases = [
        (temperature, soc)
        for temperature, socs in CALENDAR_CASES_CONFIG.items()
        for soc in socs
    ]

    assert [(case.ambient_temperature, case.soc) for case in result] == expected_cases
    assert all(isinstance(case.current_profile, ConstantCurrent) for case in result)
    assert all(case.current_profile(0.0) == 0.0 for case in result)
    assert all(case.simulation_time == CALENDAR_SIMULATION_TIME for case in result)
    assert [case.name for case in result] == [
        f"SOC = {soc * 100:.0f}%"
        for _, socs in CALENDAR_CASES_CONFIG.items()
        for soc in socs
    ]


def test_create_cycling_cases_has_expected_structure():
    result = create_cycling_cases()

    expected_cases = [
        (temperature, soc, filename, simulation_time)
        for temperature, profiles in CYCLING_CASES_CONFIG.items()
        for soc, filename, simulation_time in profiles
    ]

    assert all(isinstance(case.current_profile, FileCurrent) for case in result)

    expected_names = {
        "soc_0_25_rated.csv": "SOC: 0 - 25% rated",
        "soc_75_100_rated.csv": "SOC: 75 - 100% rated",
        "soc_0_100_rated.csv": "SOC: 0 - 100% rated",
        "soc_0_100_std.csv": "SOC: 0 - 100% std",
    }

    assert [
        (case.ambient_temperature, case.soc, case.name, case.simulation_time)
        for case in result
    ] == [
        (temperature, soc, expected_names[filename], simulation_time)
        for temperature, soc, filename, simulation_time in expected_cases
    ]


def test_calendar_simulation_time_has_expected_value():
    assert CALENDAR_SIMULATION_TIME == 2.0 * 365 * 24 * 3600
