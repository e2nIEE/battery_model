"""Linear cycle and calendar aging of pandapower storage elements."""

import logging
import math

from pandapower.auxiliary import pandapowerNet
from pandapower.control.basic_controller import Controller
from pandapower.pp_types import Int

logger = logging.getLogger(__name__)

HOURS_PER_DAY = 24.0
HOURS_PER_YEAR = 8760.0


class StorageAgingController(Controller):
    """
    Reduces the capacity of a storage during a time series simulation, independent of how the storage is operated.

    The state of health (SOH) decreases linearly with the energy throughput and with time:

    .. math::

        SOH = SOH_0 - (1 - SOH_{EOL}) \\cdot \\left( \\frac{E_{throughput}}{2 \\cdot E_{nom} \\cdot N_{cycles}}
        + \\frac{t}{T_{calendar}} \\right)

    The energy throughput is the sum of charged and discharged energy at the grid connection. It is counted once per
    time step after the power flow, so the number of controller iterations has no influence. The capacity
    ``net.storage.max_e_mwh`` is set to :math:`E_{nom} \\cdot SOH` whenever the update interval is completed. Results
    logged by the OutputWriter show the state at the beginning of a time step.

    The controller never changes the power or ``soc_percent``. As the SOC refers to the current capacity and stays
    constant when the capacity is reduced, the stored energy decreases by the same share as the capacity.

    Operational controllers have to read ``max_e_mwh`` from ``net.storage`` in every time step to consider the aging.

    The following columns are added to ``net.storage``: ``soh_percent``, ``equivalent_full_cycles``,
    ``cycle_aging_percent`` and ``calendar_aging_percent``.

    The model does not consider temperature, SOC level, depth of discharge, current rate, efficiency or a reduction of
    the available power. Below ``soh_eol`` the linear aging is an extrapolation. Other aging models can be implemented
    by overriding :meth:`calculate_soh_loss`.

    Parameters:
        net: pandapower network
        storage_index: index of the storage in net.storage
        soh_eol: SOH at the end of life [-], for example 0.8
        cycle_life: equivalent full cycles until soh_eol is reached by cycle aging only, inf disables cycle aging
        calendar_life_years: years until soh_eol is reached by calendar aging only, inf disables calendar aging
        update_interval_days: time between two updates of SOH and capacity [d]
        time_step_h: duration of every simulated time step [h]
        initial_soh: SOH at the beginning of the simulation [-]
        nominal_e_mwh: capacity of the new storage [MWh], net.storage.max_e_mwh is used if None. It has to be given if
            max_e_mwh is already reduced by aging.
        in_service: whether the storage ages
        order: order within the level, not relevant for the results
        level: level of the controller, not relevant for the results

    Keyword Args:
        Additional keyword arguments passed to the base Controller class.

    Raises:
        ValueError: if the storage does not exist or a parameter is outside of its valid range

    Example:
        >>> StorageAgingController(net, storage_index=0, soh_eol=0.8, cycle_life=5000, calendar_life_years=15)
        >>> run_timeseries(net, time_steps=range(35040))
        >>> net.controller.object.iat[-1].apply_aging(net)  # include the incomplete last interval
    """

    def __init__(
        self,
        net: pandapowerNet,
        storage_index: Int,
        soh_eol: float,
        cycle_life: float,
        calendar_life_years: float,
        update_interval_days: float = 91.0,
        time_step_h: float = 0.25,
        initial_soh: float = 1.0,
        nominal_e_mwh: float | None = None,
        in_service: bool = True,
        order: int = 0,
        level: int = 0,
        **kwargs,
    ):
        if storage_index not in net.storage.index:
            raise ValueError(f"Storage {storage_index} does not exist in net.storage.")
        if nominal_e_mwh is None:
            nominal_e_mwh = net.storage.at[storage_index, "max_e_mwh"]
        if not 0.0 <= soh_eol < 1.0:
            raise ValueError(f"soh_eol must be in [0, 1), got {soh_eol}.")
        if not 0.0 < initial_soh <= 1.0:
            raise ValueError(f"initial_soh must be in (0, 1], got {initial_soh}.")
        for name, value in (("cycle_life", cycle_life), ("calendar_life_years", calendar_life_years)):
            if not value > 0.0:
                raise ValueError(f"{name} must be greater than 0, got {value}.")
        for name, value in (
            ("update_interval_days", update_interval_days),
            ("time_step_h", time_step_h),
            ("nominal_e_mwh", nominal_e_mwh),
        ):
            if not (value > 0.0 and math.isfinite(value)):
                raise ValueError(f"{name} must be finite and greater than 0, got {value}.")

        kwargs.setdefault("matching_params", {"storage_index": storage_index})
        # The aging never changes the power flow model, so fast time series calculations remain possible.
        kwargs.setdefault("recycle", {"trafo": False, "gen": False, "bus_pq": False})
        super().__init__(net, in_service=in_service, order=order, level=level, initial_run=False, **kwargs)

        self.storage_index = int(storage_index)
        self.soh_eol = float(soh_eol)
        self.cycle_life = float(cycle_life)
        self.calendar_life_years = float(calendar_life_years)
        self.update_interval_h = float(update_interval_days) * HOURS_PER_DAY
        self.time_step_h = float(time_step_h)
        self.initial_soh = float(initial_soh)
        self.nominal_e_mwh = float(nominal_e_mwh)
        self.reset(net)

    def reset(self, net: pandapowerNet) -> None:
        """
        Restores the state at the beginning of the simulation, including the capacity in net.storage.

        Without a reset, a further time series simulation continues with the aged storage.

        Parameters:
            net: pandapower network
        """
        self.soh = self.initial_soh
        self.equivalent_full_cycles = 0.0
        self.cycle_aging = 0.0
        self.calendar_aging = 0.0
        self._start_interval()
        self._write_to_net(net)

    def is_converged(self, net: pandapowerNet) -> bool:
        """
        The controller has no control target and therefore never causes additional power flows.

        Parameters:
            net: pandapower network

        Returns:
            always True
        """
        return True

    def finalize_step(self, net: pandapowerNet, time) -> None:
        """
        Counts time and energy throughput of the completed time step and applies the aging if the interval is completed.

        The power is unknown if the power flow did not converge. Such a time step only contributes to calendar aging.

        Parameters:
            net: pandapower network
            time: current time step
        """
        self.interval_h += self.time_step_h
        if net.converged:
            self.interval_throughput_mwh += abs(self._get_power(net)) * self.time_step_h
        else:
            logger.warning(
                f"Power flow did not converge in time step {time}: "
                f"no cycle aging is considered for storage {self.storage_index}."
            )
        if self.interval_h >= self.update_interval_h - 1e-9:
            self.apply_aging(net)

    def calculate_soh_loss(self, throughput_mwh: float, duration_h: float) -> tuple[float, float]:
        """
        Calculates the SOH loss of a time interval.

        Parameters:
            throughput_mwh: sum of charged and discharged energy [MWh]
            duration_h: duration of the interval [h]

        Returns:
            SOH loss by cycle aging and by calendar aging [-]
        """
        loss_until_eol = 1.0 - self.soh_eol
        full_cycles = throughput_mwh / (2.0 * self.nominal_e_mwh)
        cycle_loss = loss_until_eol * full_cycles / self.cycle_life
        calendar_loss = loss_until_eol * duration_h / (self.calendar_life_years * HOURS_PER_YEAR)
        return cycle_loss, calendar_loss

    def apply_aging(self, net: pandapowerNet) -> None:
        """
        Applies the aging counted since the last update to the SOH and to the capacity in net.storage.

        This is done automatically at the end of every update interval. Call it after the simulation to include the
        incomplete last interval. Repeated calls have no further effect.

        Parameters:
            net: pandapower network
        """
        cycle_loss, calendar_loss = self.calculate_soh_loss(self.interval_throughput_mwh, self.interval_h)
        self.equivalent_full_cycles += self.interval_throughput_mwh / (2.0 * self.nominal_e_mwh)
        self.cycle_aging += cycle_loss
        self.calendar_aging += calendar_loss
        previous_soh = self.soh
        self.soh = max(0.0, self.initial_soh - self.cycle_aging - self.calendar_aging)
        if self.soh < self.soh_eol <= previous_soh:
            logger.warning(f"Storage {self.storage_index} reached its end of life (SOH {self.soh:.3f}).")
        self._start_interval()
        self._write_to_net(net)

    def _start_interval(self) -> None:
        self.interval_throughput_mwh = 0.0
        self.interval_h = 0.0

    def _get_power(self, net: pandapowerNet) -> float:
        """Active power used in the last power flow [MW]."""
        # net.res_storage is not updated in fast time series calculations that only provide voltages. The power is
        # therefore calculated like in net.res_storage, where _is_elements also excludes storages at isolated buses.
        storage = net.storage
        position = storage.index.get_loc(self.storage_index)
        is_supplied = bool(net._is_elements["storage"][position])
        if not is_supplied:
            return 0.0
        return float(storage.at[self.storage_index, "p_mw"] * storage.at[self.storage_index, "scaling"])

    def _write_to_net(self, net: pandapowerNet) -> None:
        values = {
            "max_e_mwh": self.nominal_e_mwh * self.soh,
            "soh_percent": self.soh * 100.0,
            "equivalent_full_cycles": self.equivalent_full_cycles,
            "cycle_aging_percent": self.cycle_aging * 100.0,
            "calendar_aging_percent": self.calendar_aging * 100.0,
        }
        for column, value in values.items():
            net.storage.at[self.storage_index, column] = value
