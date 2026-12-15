"""
Solver parameters.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SolverParameters:
    """
    Definition of solver parameters.

    Parameters
    ----------
    absolute_tolerances:
        Absolute error tolerances.
    relative_tolerance :
        Relative error tolerance (default: 1e-6).
    method:
        ODE solver method. Default is 'BDF'.
        Examples:
            'BDF' (default): implicit multistep solver for stiff ODEs
            'Radau': implicit Runge-Kutta solver for stiff ODEs
            'LSODA': automatically switches between stiff and non-stiff methods
            'RK45': explicit Runge-Kutta method for non-stiff ODEs
    first_step :
        Initial solver step size. If 'None', it is chosen automatically.
    maximum_step :
        Maximum allowed solver step size (default: 'inf').
    """

    absolute_tolerances: np.ndarray
    relative_tolerance: float = 1e-6
    method: str = "BDF"
    first_step: float | None = 1e-4
    maximum_step: float = np.inf


def create_absolute_tolerances(
    num_sei_segments: int,
) -> np.ndarray:
    """
    Creates individual absolute tolerances for all state variables considering dimension of state variable.

    Parameters
    ----------
    num_sei_segments:
        Number of SEI segments.

    Return
    ------
    np.ndarray:
        Array of absolute tolerances for all state variable
    """

    return np.array([
        1e-4,                           # RC voltage 1
        1e-4,                           # RC voltage 2
        1e-4,                           # RC voltage 3
        1e-5,                           # state of charge
        1e-2,                           # temperature
        *([1e-8] * num_sei_segments),   # solvent concentration
        1e-12,                          # SEI thickness
        1e-4,                           # crack surface area
        1e-8,                           # capacity loss
    ])