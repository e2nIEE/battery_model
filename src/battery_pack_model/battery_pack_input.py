"""
Data from pandapower element 'net.storage' and 'battery_pack_config.py'.
Values are validated and converted for battery model.

Unit conversions:
    Energy: MWh -> Wh
    Power: MW -> W
    Apparent power: MVA -> VA
    Reactive power: MVAr -> var
    SOC: percent -> fraction
"""

from collections.abc import Mapping
from dataclasses import dataclass
import numpy as np
import pandapower as pp
from typing import Any


@dataclass(frozen=True, slots=True)
class BatteryPackInput:
    """
    Definition of input data for a battery pack, using model units.
    """

    storage_index: int
    bus: int
    in_service: bool

    # Energy and initial state
    max_energy: float
    min_energy: float | None
    initial_soc: float

    # Active power
    min_power: float | None
    max_power: float | None

    # Apparent and reactive power
    apparent_power: float | None
    reactive_power: float | None
    min_reactive_power: float | None
    max_reactive_power: float | None

    # Additional physical parameters
    nominal_voltage: float
    ambient_temperature: float
    initial_temperature: float | None


def read_battery_pack_inputs(
    net: pp.pandapowerNet,
    configs: Mapping[int, Mapping[str, float]],
) -> dict[int, BatteryPackInput]:
    """
    Reads and validates battery-pack data from net.storage and battery_pack_config.py.
    Only storage elements with a matching entry in 'configs' are returned. Elements with 'in_service=False' are
    included in the returned mapping, so the caller can explicitly decide how to handle them.

    Parameters
    ----------
    net:
        pandapower net.
    configs:
        Additional physical parameters keyed by storage index. Each entry requires
        'nominal_voltage'
        'ambient_temperature'
        'initial_temperature' is optional (default: ambient temperature if 'None')

    Returns
    -------
    dict[int, BatteryPackInput]:
        Validated input data keyed by storage index.

    Raises
    ------
    ValueError:
        If storage index, required field, configuration value, or physical constraint are invalid.
    """

    if net.storage.empty:
        raise ValueError("net.storage contains no storage elements.")

    if not net.storage.index.is_unique:
        raise ValueError("net.storage index must be unique.")

    if "in_service" not in net.storage.columns:
        raise ValueError("net.storage has no 'in_service' column.")

    allowed_config_keys = {
        "nominal_voltage",
        "ambient_temperature",
        "initial_temperature",
    }

    required_config_keys = {
        "nominal_voltage",
        "ambient_temperature",
    }

    result: dict[int, BatteryPackInput] = {}

    for storage_index, config in configs.items():
        if isinstance(storage_index, bool) or not isinstance(storage_index, (int, np.integer)):
            raise ValueError(f"Storage index must be an integer, got {storage_index!r}.")

        storage_index = int(storage_index)

        if storage_index not in net.storage.index:
            raise ValueError(f"Storage index {storage_index} does not exist in net.storage.")

        if not isinstance(config, Mapping):
            raise ValueError(f"Configuration for storage {storage_index} must be a mapping.")

        missing_keys = required_config_keys - config.keys()

        if missing_keys:
            raise ValueError(
                f"Configuration for storage {storage_index} is missing "
                f"required keys: {sorted(missing_keys)}."
            )

        unknown_keys = config.keys() - allowed_config_keys

        if unknown_keys:
            raise ValueError(
                f"Configuration for storage {storage_index} contains "
                f"unknown keys: {sorted(unknown_keys)}."
            )

        # Service status
        service_value = net.storage.at[storage_index, "in_service"]

        if not isinstance(service_value, (bool, np.bool_)):
            raise ValueError(f"net.storage[{storage_index}].in_service must be boolean.")

        in_service = bool(service_value)

        # Bus
        bus_value = _read_required_storage_value(net, storage_index, "bus")

        if not bus_value.is_integer():
            raise ValueError(f"net.storage[{storage_index}].bus must be an integer.")

        bus = int(bus_value)

        if bus not in net.bus.index:
            raise ValueError(f"net.storage[{storage_index}] references unknown bus {bus}.")

        # Energy and initial state of charge
        max_energy_mwh = _read_positive(
            _read_required_storage_value(net, storage_index, "max_e_mwh"),
            f"net.storage[{storage_index}].max_e_mwh",
        )
        min_energy_mwh = _read_optional_storage_value(net, storage_index, "min_e_mwh")

        if min_energy_mwh is not None and not (0.0 <= min_energy_mwh < max_energy_mwh):
            raise ValueError(f"net.storage[{storage_index}].min_e_mwh must satisfy 0 <= min_e_mwh < max_e_mwh.")

        soc_percent = _read_required_storage_value(net, storage_index, "soc_percent")

        if not 0.0 <= soc_percent <= 100.0:
            raise ValueError(f"net.storage[{storage_index}].soc_percent must be between 0 and 100.")

        initial_soc = soc_percent / 100.0
        initial_energy_mwh = max_energy_mwh * initial_soc

        if min_energy_mwh is not None and initial_energy_mwh < min_energy_mwh:
            raise ValueError(f"net.storage[{storage_index}] initial energy is below min_e_mwh.")

        # Active power
        initial_power_mw = _read_required_storage_value(net, storage_index, "p_mw")
        min_power_mw = _read_optional_storage_value(net, storage_index, "min_p_mw")
        max_power_mw = _read_optional_storage_value(net, storage_index, "max_p_mw")

        if min_power_mw is not None and max_power_mw is not None and min_power_mw > max_power_mw:
            raise ValueError(f"net.storage[{storage_index}].min_p_mw exceeds max_p_mw.")

        if min_power_mw is not None and initial_power_mw < min_power_mw:
            raise ValueError(f"net.storage[{storage_index}].p_mw is below min_p_mw.")

        if max_power_mw is not None and initial_power_mw > max_power_mw:
            raise ValueError(f"net.storage[{storage_index}].p_mw exceeds max_p_mw.")

        # Apparent and reactive power
        apparent_power_mva = _read_optional_storage_value(net, storage_index, "sn_mva")
        reactive_power_mvar = _read_optional_storage_value(net, storage_index, "q_mvar")
        min_reactive_power_mvar = _read_optional_storage_value(net, storage_index, "min_q_mvar")
        max_reactive_power_mvar = _read_optional_storage_value(net, storage_index, "max_q_mvar")

        if apparent_power_mva is not None and apparent_power_mva < 0.0:
            raise ValueError(f"net.storage[{storage_index}].sn_mva must be >= 0.")

        if (
            min_reactive_power_mvar is not None
            and max_reactive_power_mvar is not None
            and min_reactive_power_mvar > max_reactive_power_mvar
        ):
            raise ValueError(f"net.storage[{storage_index}].min_q_mvar exceeds max_q_mvar.")

        if (
            reactive_power_mvar is not None
            and min_reactive_power_mvar is not None
            and reactive_power_mvar < min_reactive_power_mvar
        ):
            raise ValueError(f"net.storage[{storage_index}].q_mvar is below min_q_mvar.")

        if (
            reactive_power_mvar is not None
            and max_reactive_power_mvar is not None
            and reactive_power_mvar > max_reactive_power_mvar
        ):
            raise ValueError(f"net.storage[{storage_index}].q_mvar exceeds max_q_mvar.")

        # Check initial apparent power if the relevant values are available
        if apparent_power_mva is not None and reactive_power_mvar is not None:
            initial_apparent_power_mva = float(np.hypot(initial_power_mw, reactive_power_mvar))

            if initial_apparent_power_mva > apparent_power_mva:
                raise ValueError(f"net.storage[{storage_index}] initial apparent power exceeds sn_mva.")

        # Additional physical configuration
        nominal_voltage = _read_positive(
            config.get("nominal_voltage"),
            f"configs[{storage_index}].nominal_voltage",
        )

        ambient_temperature = _read_positive(
            config.get("ambient_temperature"),
            f"configs[{storage_index}].ambient_temperature",
        )

        initial_temperature = _read_positive(
            config.get("initial_temperature", ambient_temperature),
            f"battery_pack_configs[{storage_index}]['initial_temperature']",
        )

        # Convert to model units and check converted values remain finite
        converted: dict[str, float] = {
            "max_energy": max_energy_mwh * 1e6,
            "nominal_voltage": nominal_voltage,
            "ambient_temperature": ambient_temperature,
            "initial_temperature": initial_temperature,
        }

        optional_values = {
            "min_energy": min_energy_mwh,
            "min_power": min_power_mw,
            "max_power": max_power_mw,
            "apparent_power": apparent_power_mva,
            "reactive_power": reactive_power_mvar,
            "min_reactive_power": min_reactive_power_mvar,
            "max_reactive_power": max_reactive_power_mvar,
        }

        for name, value in optional_values.items():
            if value is not None:
                converted[name] = value * 1e6

        for name, value in converted.items():
            if not np.isfinite(value):
                raise ValueError(f"Converted {name} for storage {storage_index} must be finite.")

        result[storage_index] = BatteryPackInput(
            storage_index=storage_index,
            bus=bus,
            in_service=in_service,
            max_energy=converted["max_energy"],
            min_energy=converted.get("min_energy"),
            initial_soc=initial_soc,
            min_power=converted.get("min_power"),
            max_power=converted.get("max_power"),
            apparent_power=converted.get("apparent_power"),
            reactive_power=converted.get("reactive_power"),
            min_reactive_power=converted.get("min_reactive_power"),
            max_reactive_power=converted.get("max_reactive_power"),
            nominal_voltage=converted["nominal_voltage"],
            ambient_temperature=converted["ambient_temperature"],
            initial_temperature=converted["initial_temperature"],
        )

    return result


def _read_required_storage_value(
    net: pp.pandapowerNet,
    storage_index: int,
    field: str,
) -> float:
    """
    Reads a required numeric value from net.storage.

    Parameters
    ----------
    net:
        pandapower net.
    storage_index:
        Index of storage element in net.storage.
    field:
        Column to read.

    Returns
    -------
    float:
        Value of required field.

    Raises
    ------
    ValueError:
        If required column is missing.
    """

    if field not in net.storage.columns:
        raise ValueError(f"net.storage has no required column {field!r}.")

    return _read_required_number(net.storage.at[storage_index, field], f"net.storage[{storage_index}].{field}")


def _read_optional_storage_value(
    net: pp.pandapowerNet,
    storage_index: int,
    field: str,
) -> float | None:
    """
    Reads an optional numeric value from net.storage.

    Parameters
    ----------
    net:
        pandapower net.
    storage_index:
        Index of storage element in net.storage.
    field:
        Column to read.

    Returns
    -------
    float | None:
        Value of optional field or 'None'.
    """

    if field not in net.storage.columns:
        return None

    return _read_optional_number(net.storage.at[storage_index, field], f"net.storage[{storage_index}].{field}",)


def _read_required_number(
    value: Any,
    name: str,
) -> float:
    """
    Converts a required value to a finite float.

    Parameters
    ----------
    value:
        Value to convert.
    name:
        Name used in error messages.

    Returns
    -------
    float:
        Converted value.

    Raises
    ------
    ValueError:
        If required value is missing, non-numeric, or non-finite.
    """

    if value is None:
        raise ValueError(f"{name} is required.")

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc

    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")

    return result


def _read_optional_number(
    value: Any,
    name: str,
) -> float | None:
    """
    Converts an optional value to a finite float or None.

    Parameters
    ----------
    value:
        Value to convert.
    name:
        Name used in error messages.

    Returns
    -------
    float | None:
        Converted value, or 'None' for an unset optional value.

    Raises
    ------
    ValueError:
        If optional value is non-numeric, or non-finite.
    """

    if value is None:
        return None

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not boolean.")

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc

    if np.isnan(result):
        return None

    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")

    return result


def _read_positive(
    value: Any,
    name: str,
) -> float:
    """
    Validates that a numeric value is strictly positive.

    Parameters
    ----------
    value:
        Value to validate.
    name:
        Name used in error messages.

    Returns
    -------
    float:
        Validated positive value.

    Raises
    ------
    ValueError:
        If value is <= 0.
    """

    result = _read_required_number(value, name)

    if result <= 0:
        raise ValueError(f"{name} must be > 0, got {result}.")

    return result