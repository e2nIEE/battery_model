"""
Battery state representation.
"""

from dataclasses import dataclass
import numpy as np
from typing import Self

from .battery_parameters import BatteryParameters


@dataclass(slots=True)
class BatteryState:
    """
    Definition of state-vector layout.

    Parameters
    ----------
    rc_voltage_1:
        RC voltage 1 - state_vector[0].
    rc_voltage_2:
        RC voltage 2 - state_vector[1].
    rc_voltage_3:
        RC voltage 3 - state_vector[2].
    soc:
        State of charge - state_vector[3].
    temperature:
        Battery temperature - state_vector[4].
    solvent_concentration:
        Solvent concentration in the SEI - state_vector[5:5+num_sei_segments].
    sei_thickness:
        SEI thickness - state_vector[-3].
    crack_surface_area:
        Crack surface area - state_vector[-2].
    capacity_loss:
        Battery capacity loss - state_vector[-1].
    """

    rc_voltage_1: float
    rc_voltage_2: float
    rc_voltage_3: float
    soc: float
    temperature: float
    solvent_concentration: np.ndarray
    sei_thickness: float
    crack_surface_area: float
    capacity_loss: float

    def to_array(self) -> np.ndarray:
        """
        Converts battery state to solver state vector.

        Returns
        -------
        np.ndarray:
            Solver state vector.
        """

        return np.concatenate((
                np.array(
                    [
                        self.rc_voltage_1,
                        self.rc_voltage_2,
                        self.rc_voltage_3,
                        self.soc,
                        self.temperature,
                    ],
                    dtype=float,
                ),
                np.asarray(self.solvent_concentration, dtype=float),
                np.array(
                    [
                        self.sei_thickness,
                        self.crack_surface_area,
                        self.capacity_loss,
                    ],
                    dtype=float,
                ),
            )
        )


    @classmethod
    def from_array(
        cls,
        state_vector: np.ndarray,
        num_sei_segments: int,
    ) -> Self:
        """
        Converts solver state vector to battery state.

        Parameters
        ----------
        state_vector:
            State vector.
        num_sei_segments:
            Number of SEI segments.

        Returns
        -------
        BatteryState:
            Battery state.
        """

        return cls(
            rc_voltage_1=float(state_vector[0]),
            rc_voltage_2=float(state_vector[1]),
            rc_voltage_3=float(state_vector[2]),
            soc=float(state_vector[3]),
            temperature=float(state_vector[4]),
            solvent_concentration=np.asarray(state_vector[5 : 5 + num_sei_segments], dtype=float),
            sei_thickness=float(state_vector[-3]),
            crack_surface_area=float(state_vector[-2]),
            capacity_loss=float(state_vector[-1]),
        )


def create_initial_state(
    initial_soc: float,
    initial_temperature: float,
    params: BatteryParameters,
) -> BatteryState:
    """
    Creates initial battery state.

    Parameters
    ----------
    initial_soc:
        Initial state of charge.
    initial_temperature:
        Initial battery temperature.
    params:
        Battery parameters.

    Returns
    -------
    BatteryState:
        Initial battery state.
    """

    return BatteryState(
        rc_voltage_1=0.0,
        rc_voltage_2=0.0,
        rc_voltage_3=0.0,
        soc=initial_soc,
        temperature=initial_temperature,
        solvent_concentration=np.full(params.num_sei_segments, params.std_solvent_concentration, dtype=float),
        sei_thickness=params.initial_sei_thickness,
        crack_surface_area=params.initial_crack_surface_area,
        capacity_loss=0.0,
    )