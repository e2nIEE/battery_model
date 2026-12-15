"""
Reset functions.
"""

import csv
from dataclasses import dataclass
import numpy as np
from pathlib import Path
from typing import Callable

from .battery import calculate_battery_current_from_profile, calculate_battery_current_from_power
from .battery_parameters import BatteryParameters
from .paths import RESET_EVENTS_DIR
from .state import BatteryState
from .utils import (_sanitize_case_name, get_state_constraints, reset_state_to_boundary, _get_state_indices,
                    _iter_constrained_states)


@dataclass
class ResetEvent:
    """
    Definition of event storage where a state variable was reset to its lower/upper boundary.

    Parameters
    ----------
    name:
        Name of state variable.
    state_index:
        Index of state variable in state vector.
    time:
        Simulation time at which reset occurred.
    event_value:
        State value before reset.
    reset_value:
        Value to which state was reset.
    """

    name: str
    state_index: int
    time: float
    event_value: float
    reset_value: float


def collect_reset_events(
    solution,
    params: BatteryParameters,
    current_profile: Callable[[float], float] | None = None,
    power: float | None = None,
    num_batteries_series: int = 1,
    num_batteries_parallel: int = 1,
) -> list[ResetEvent]:
    """
    Collects reset events for state variables and current at the end of a time step.

    Parameters
    ----------
    solution:
        Solver solution returned by 'solve_ivp'.
    params:
        Battery parameters.
    current_profile:
        Battery current profile.
    power:
        Requested battery pack power.
    num_batteries_series:
        Number of batteries in series per parallel string.
    num_batteries_parallel:
        Number of parallel strings in battery pack.

    Returns
    -------
    list[ResetEvent]:
        List of reset events.
    """

    reset_events: list[ResetEvent] = []

    state_constraints = get_state_constraints(params)
    soc_constraint = state_constraints["soc"]
    soc_index = _get_state_indices(params.num_sei_segments)["soc"]
    assert isinstance(soc_index, int)

    for time in solution.t:
        state_vector = np.asarray(solution.sol(time), dtype=float)

        # ---------------------------------------------------------
        # 0. Reset state to boundaries
        # ---------------------------------------------------------

        reset_state_vector = reset_state_to_boundary(
            state_vector=state_vector,
            state_constraints=state_constraints,
            num_sei_segments=params.num_sei_segments,
        )

        # ---------------------------------------------------------
        # 1. State boundary reset events
        # ---------------------------------------------------------

        for name, index, _ in _iter_constrained_states(params.num_sei_segments, state_constraints):
            original_value = float(state_vector[index])
            corrected_value = float(reset_state_vector[index])

            if corrected_value != original_value:
                reset_events.append(
                    ResetEvent(
                        name=name,
                        state_index=index,
                        time=float(time),
                        event_value=original_value,
                        reset_value=corrected_value,
                    )
                )

        # -------------------------------------------------------------
        # 2. Current reset events
        # -------------------------------------------------------------

        state = BatteryState.from_array(
            reset_state_vector,
            params.num_sei_segments,
        )

        # Calculate requested current without SOC limits
        if current_profile is not None:
            current = calculate_battery_current_from_profile(
                time=time,
                current_profile=current_profile,
                state=state,
                params=params,
                apply_soc_limits=False,
            )
        elif power is not None:
            current, _ = calculate_battery_current_from_power(
                power=power,
                state=state,
                params=params,
                num_batteries_series=num_batteries_series,
                num_batteries_parallel=num_batteries_parallel,
                apply_soc_limits=False,
            )
        else:
            raise ValueError("Either current_profile or power must be provided.")

        current_event = None

        if (
            current > 0.0
            and soc_constraint.upper is not None
            and state.soc >= soc_constraint.upper
        ):
            current_event = "current_soc_upper_limit"
        elif (
            current < 0.0
            and soc_constraint.lower is not None
            and state.soc <= soc_constraint.lower
        ):
            current_event = "current_soc_lower_limit"

        if current_event is not None:
            reset_events.append(
                ResetEvent(
                    name=current_event,
                    state_index=soc_index,
                    time=float(time),
                    event_value=current,
                    reset_value=0.0,
                )
            )

    return sorted(reset_events, key=lambda event: event.time)


def save_reset_events(
    results,
    aging_type: str,
    output_directory: str | Path = RESET_EVENTS_DIR,
) -> None:
    """
    Saves reset events to a CSV file in specified output directory.

    Parameters
    ----------
    results:
        Simulation results indexed by (temperature, soc).
    aging_type:
        Aging type ("calendar" or "cycling").
    output_directory:
        Root output directory.
    """

    output_directory = Path(output_directory) / aging_type
    output_directory.mkdir(parents=True, exist_ok=True)

    # Group results by temperature
    temperatures = sorted({temperature for temperature, _ in results.keys()})

    for temperature in temperatures:
        filename = output_directory / f"{aging_type}_reset_T{temperature:.0f}.csv"

        with filename.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, delimiter=",")
            writer.writerow(
                [
                    "case",
                    "time_s",
                    "variable",
                    "event_value",
                    "reset_value",
                ]
            )

            for (temp, _), result in results.items():
                if temp != temperature:
                    continue

                case_name = result.parameters.get(
                    "name",
                    f"SOC{result.parameters['soc'] * 100:.0f}",
                )

                safe_case_name = _sanitize_case_name(case_name)

                for event in result.reset_events:
                    writer.writerow(
                        [
                            safe_case_name,
                            event.time,
                            event.name,
                            event.event_value,
                            event.reset_value,
                        ]
                    )