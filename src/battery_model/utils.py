"""
Battery model utility functions.
"""

from dataclasses import dataclass
import numpy as np
import re

from .battery_parameters import BatteryParameters


def arrhenius_rate_factor(
    activation_energy: float,
    temperature: float,
    reference_temperature: float,
    gas_constant: float,
) -> float:
    """
    Calculates Arrhenius temperature factor for reaction rates.

    Parameters
    ----------
    activation_energy:
        Activation energy for Arrhenius temperature factor.
    temperature:
        Battery temperature.
    reference_temperature:
        Reference temperature.
    gas_constant:
        Gas constant.

    Returns
    -------
    float:
        Arrhenius temperature factor.
    """

    return np.exp(-activation_energy / gas_constant * (1.0 / temperature - 1.0 / reference_temperature))


def arrhenius_resistance_factor(
    activation_energy: float,
    temperature: float,
    reference_temperature: float,
    gas_constant: float,
) -> float:
    """
    Calculates Arrhenius temperature factor for resistances.

    Parameters
    ----------
    activation_energy:
        Activation energy for Arrhenius temperature factor.
    temperature:
        Battery temperature.
    reference_temperature:
        Reference temperature.
    gas_constant:
        Gas constant.

    Returns
    -------
    float:
        Arrhenius temperature factor.
    """

    return np.exp(activation_energy / gas_constant * (1.0 / temperature - 1.0 / reference_temperature))


@dataclass(frozen=True)
class StateConstraint:
    """
    Definition of state constraints for a quantity.

    Parameters
    ----------
    name:
        Name of quantity.
    lower:
        Lower boundary.
    upper:
        Upper boundary.
    """

    name: str
    lower: float | None = None
    upper: float | None = None


def get_state_constraints(
    params: BatteryParameters,
) -> dict[str, StateConstraint]:
    """
    Sets state constraints for state variables.

    Parameters
    ----------
    params:
        Battery parameters.

    Returns
    -------
     dict[str, StateConstraint]:
        Dictionary of state variable names and state constraints.
    """

    return {
        "soc": StateConstraint(
            name="soc",
            lower=0.0,
            upper=1.1,
        ),
#        "sei_thickness": StateConstraint(
#            name="sei_thickness",
#            lower=params.initial_sei_thickness,
#        ),
        "crack_surface_area": StateConstraint(
            name="crack_surface_area",
            lower=0.0,
            upper=params.active_surface_area,
        ),
#        "capacity_loss": StateConstraint(
#            name="capacity_loss",
#            lower=0.0,
#        ),
#        "solvent_concentration": StateConstraint(
#            name="solvent_concentration",
#            lower=0.0,
#        ),
    }


def reset_state_to_boundary(
    state_vector: np.ndarray,
    state_constraints: dict[str, StateConstraint],
    num_sei_segments: int,
) -> np.ndarray:
    """
    Resets local state vector onto its defined boundaries.
    The original solver state vector remains unchanged.

    Parameters
    ----------
    state_vector:
        State vector.
    state_constraints:
        State constraints.
    num_sei_segments:
        Number of SEI segments.

    Returns
    -------
    np.ndarray:
        Reset state vector.
    """

    reset = np.array(state_vector, dtype=float, copy=True)

    for name, index, constraint in _iter_constrained_states(num_sei_segments, state_constraints):
        if constraint.lower is not None:
            reset[index] = max(reset[index], constraint.lower)

        if constraint.upper is not None:
            reset[index] = min(reset[index], constraint.upper)

    return reset


def reset_derivative_at_boundary(
    state_vector: np.ndarray,
    derivatives: np.ndarray,
    state_constraints: dict[str, StateConstraint],
    num_sei_segments: int,
) -> np.ndarray:
    """
    Resets derivatives to prevent from pointing outwards at state boundary.
    The state vector is assumed to be the projected working state.

    Parameters
    ----------
    state_vector:
        State vector.
    derivatives:
        State vector derivatives.
    state_constraints:
        State constraints.
    num_sei_segments:
        Number of SEI segments.

    Returns
    -------
    np.ndarray:
        Reset state vector derivatives.
    """

    reset = np.array(derivatives, dtype=float, copy=True)

    for name, index, constraint in _iter_constrained_states(num_sei_segments, state_constraints):
        value = float(state_vector[index])
        original_derivative = float(reset[index])
        reset_derivative = original_derivative

        if constraint.lower is not None and value <= constraint.lower and original_derivative < 0.0:
            reset_derivative = 0.0

        elif constraint.upper is not None and value >= constraint.upper and original_derivative > 0.0:
            reset_derivative = 0.0

        reset[index] = reset_derivative

    return reset


def _get_state_indices(num_sei_segments: int) -> dict[str, int | slice]:
    """
    Returns state-vector indices for all state variables.

    Parameters
    ----------
    num_sei_segments:
        Number of SEI segments.

    Returns
    -------
    dict[str, int | slice]:
        Dictionary of state-vector names and indices for all state variables.
    """

    return {
        "rc_voltage_1": 0,
        "rc_voltage_2": 1,
        "rc_voltage_3": 2,
        "soc": 3,
        "temperature": 4,
        "solvent_concentration": slice(5, 5 + num_sei_segments),
        "sei_thickness": -3,
        "crack_surface_area": -2,
        "capacity_loss": -1,
    }


def _iter_constrained_states(
    num_sei_segments: int,
    state_constraints: dict[str, StateConstraint],
):
    """
    Yields (name, index, constraint) for every constrained state.

    Parameters
    ----------
    num_sei_segments:
        Number of SEI segments.
    state_constraints:
        State constraints.
    """

    indices = _get_state_indices(num_sei_segments)

    for name, constraint in state_constraints.items():
        index = indices[name]

        if isinstance(index, slice):
            for i, state_index in enumerate(range(index.start, index.stop)):
                yield f"{name}_{i}", state_index, constraint
        else:
            yield name, index, constraint


def _sanitize_case_name(name: str) -> str:
    """
    Adjusts case name for reset events file name and plotting key.

    Parameters
    ----------
    name:
        Case name.

    Returns
    -------
    str:
        Adjusted case name.
    """

    name = name.strip()
    name = re.sub(r"SOC\s*=\s*", "SOC", name)
    name = re.sub(r"\s*-\s*", "_", name)
    name = re.sub(r"\W+", "_", name)
    name = re.sub(r"_+", "_", name)

    return name.strip("_")