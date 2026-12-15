from dataclasses import FrozenInstanceError
import numpy as np
import pandapower as pp
import pandas as pd
import pytest
from typing import Any

from battery_pack_model.battery_pack_input import BatteryPackInput, read_battery_pack_inputs


def test_battery_pack_input_initialization():
    battery_input = BatteryPackInput(
        storage_index=0,
        bus=1,
        in_service=True,
        max_energy=100_000.0,
        min_energy=10_000.0,
        initial_soc=0.5,
        min_power=-50_000.0,
        max_power=50_000.0,
        apparent_power=60_000.0,
        reactive_power=10_000.0,
        min_reactive_power=-20_000.0,
        max_reactive_power=20_000.0,
        nominal_voltage=1300.0,
        ambient_temperature=298.15,
        initial_temperature=303.15,
    )

    assert battery_input.storage_index == 0
    assert battery_input.bus == 1
    assert battery_input.in_service is True
    assert battery_input.max_energy == 100_000.0
    assert battery_input.min_energy == 10_000.0
    assert battery_input.initial_soc == 0.5
    assert battery_input.min_power == -50_000.0
    assert battery_input.max_power == 50_000.0
    assert battery_input.apparent_power == 60_000.0
    assert battery_input.reactive_power == 10_000.0
    assert battery_input.min_reactive_power == -20_000.0
    assert battery_input.max_reactive_power == 20_000.0
    assert battery_input.nominal_voltage == 1300.0
    assert battery_input.ambient_temperature == 298.15
    assert battery_input.initial_temperature == 303.15


def test_battery_pack_input_is_immutable():
    battery_input = BatteryPackInput(
        storage_index=0,
        bus=1,
        in_service=True,
        max_energy=100_000.0,
        min_energy=None,
        initial_soc=0.5,
        min_power=None,
        max_power=None,
        apparent_power=None,
        reactive_power=None,
        min_reactive_power=None,
        max_reactive_power=None,
        nominal_voltage=1300.0,
        ambient_temperature=298.15,
        initial_temperature=298.15,
    )

    with pytest.raises(FrozenInstanceError):
        battery_input.max_energy = 200_000.0


@pytest.fixture
def battery_net():
    net = pp.create_empty_network()
    bus = pp.create_bus(net, vn_kv=20.0)

    pp.create_storage(
        net,
        bus=bus,
        p_mw=0.01,
        max_e_mwh=0.1,
        min_e_mwh=0.02,
        soc_percent=50.0,
        min_p_mw=-0.05,
        max_p_mw=0.05,
        sn_mva=0.06,
        q_mvar=0.01,
        min_q_mvar=-0.02,
        max_q_mvar=0.02,
        in_service=True,
    )

    return net


def test_read_battery_pack_inputs(battery_net):
    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
            "initial_temperature": 303.15,
        }
    }

    result = read_battery_pack_inputs(battery_net, configs)

    assert len(result) == 1
    battery_input = result[0]
    assert battery_input.storage_index == 0
    assert battery_input.bus == 0
    assert battery_input.in_service is True
    assert battery_input.max_energy == 100_000.0
    assert battery_input.min_energy == 20_000.0
    assert battery_input.initial_soc == 0.5
    assert battery_input.min_power == -50_000.0
    assert battery_input.max_power == 50_000.0
    assert battery_input.apparent_power == 60_000.0
    assert battery_input.reactive_power == 10_000.0
    assert battery_input.min_reactive_power == -20_000.0
    assert battery_input.max_reactive_power == 20_000.0
    assert battery_input.nominal_voltage == 1300.0
    assert battery_input.ambient_temperature == 298.15
    assert battery_input.initial_temperature == 303.15


def test_read_battery_pack_inputs_with_optional_values(battery_net):
    battery_net.storage.loc[0, [
        "min_e_mwh",
        "min_p_mw",
        "max_p_mw",
        "sn_mva",
        "q_mvar",
        "min_q_mvar",
        "max_q_mvar",
    ]] = np.nan

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    result = read_battery_pack_inputs(battery_net, configs)

    battery_input = result[0]

    assert battery_input.min_energy is None
    assert battery_input.min_power is None
    assert battery_input.max_power is None
    assert battery_input.apparent_power is None
    assert battery_input.reactive_power is None
    assert battery_input.min_reactive_power is None
    assert battery_input.max_reactive_power is None
    assert battery_input.initial_temperature == 298.15


def test_read_battery_pack_inputs_includes_out_of_service_storage(battery_net):
    battery_net.storage.at[0, "in_service"] = False

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    result = read_battery_pack_inputs(battery_net, configs)

    assert 0 in result
    assert result[0].in_service is False


def test_read_battery_pack_inputs_raises_error_if_storage_is_empty():
    net = pp.create_empty_network()

    with pytest.raises(ValueError, match="contains no storage elements"):
        read_battery_pack_inputs(net, {})


def test_read_battery_pack_inputs_raises_error_if_storage_index_is_not_unique(
    battery_net,
):
    battery_net.storage = pd.concat(
        [battery_net.storage, battery_net.storage]
    )

    with pytest.raises(ValueError, match="index must be unique"):
        read_battery_pack_inputs(battery_net, {})


def test_read_battery_pack_inputs_raises_error_if_in_service_column_is_missing(
    battery_net,
):
    battery_net.storage.drop(columns=["in_service"], inplace=True)

    with pytest.raises(ValueError, match="has no 'in_service' column"):
        read_battery_pack_inputs(battery_net, {})


@pytest.mark.parametrize("storage_index", [True, 1.5, "0", None])
def test_read_battery_pack_inputs_rejects_invalid_storage_index(
    battery_net,
    storage_index,
):
    configs: dict[Any, Any] = {
        storage_index: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError, match="Storage index must be an integer"):
        read_battery_pack_inputs(battery_net, configs)


def test_read_battery_pack_inputs_rejects_unknown_storage_index(
    battery_net
):
    configs = {
        1: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError, match="does not exist in net.storage"):
        read_battery_pack_inputs(battery_net, configs)


def test_read_battery_pack_inputs_rejects_non_mapping_config(
    battery_net
):
    configs: dict[int, Any] = {0: None}

    with pytest.raises(ValueError, match="must be a mapping"):
        read_battery_pack_inputs(battery_net, configs)


def test_read_battery_pack_inputs_rejects_missing_required_config_key(
    battery_net,
):
    configs = {
        0: {
            "nominal_voltage": 1300.0,
        }
    }

    with pytest.raises(ValueError, match="missing required keys"):
        read_battery_pack_inputs(battery_net, configs)


def test_read_battery_pack_inputs_rejects_unknown_config_key(
    battery_net
):
    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
            "unknown_parameter": 1.0,
        }
    }

    with pytest.raises(ValueError, match="unknown keys"):
        read_battery_pack_inputs(battery_net, configs)


def test_read_battery_pack_inputs_accepts_numpy_integer_storage_index(
    battery_net,
):
    configs = {
        np.int64(0): {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    result = read_battery_pack_inputs(battery_net, configs)

    assert 0 in result
    assert result[0].storage_index == 0


@pytest.mark.parametrize("bus", [-1, 999])
def test_read_battery_pack_inputs_rejects_unknown_bus(
    battery_net, bus
):
    battery_net.storage.at[0, "bus"] = bus

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError, match="references unknown bus"):
        read_battery_pack_inputs(battery_net, configs)


@pytest.mark.parametrize("max_energy", [0.0, -0.1, np.inf, -np.inf, np.nan])
def test_read_battery_pack_inputs_rejects_invalid_max_energy(
    battery_net,
    max_energy,
):
    battery_net.storage.at[0, "max_e_mwh"] = max_energy

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError):
        read_battery_pack_inputs(battery_net, configs)


@pytest.mark.parametrize("soc_percent", [-0.1, 100.1, np.inf, -np.inf, np.nan])
def test_read_battery_pack_inputs_rejects_invalid_soc(
    battery_net,
    soc_percent,
):
    battery_net.storage.at[0, "soc_percent"] = soc_percent

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError):
        read_battery_pack_inputs(battery_net, configs)


@pytest.mark.parametrize("min_energy",[-0.01, 0.1, 0.11, np.inf, -np.inf])
def test_read_battery_pack_inputs_rejects_invalid_min_energy(
    battery_net,
    min_energy,
):
    battery_net.storage.at[0, "min_e_mwh"] = min_energy

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError, match="min_e_mwh"):
        read_battery_pack_inputs(battery_net, configs)


def test_read_battery_pack_inputs_rejects_initial_energy_below_minimum(
    battery_net,
):
    battery_net.storage.at[0, "min_e_mwh"] = 0.04
    battery_net.storage.at[0, "soc_percent"] = 30.0

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError, match="initial energy is below min_e_mwh"):
        read_battery_pack_inputs(battery_net, configs)


def test_read_battery_pack_inputs_rejects_min_power_above_max_power(
    battery_net,
):
    battery_net.storage.at[0, "min_p_mw"] = 0.06
    battery_net.storage.at[0, "max_p_mw"] = 0.05

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError, match="min_p_mw exceeds max_p_mw"):
        read_battery_pack_inputs(battery_net, configs)


@pytest.mark.parametrize(
    ("power", "message"),
    [(-0.06, "is below min_p_mw"), (0.06, "exceeds max_p_mw")],
)
def test_read_battery_pack_inputs_rejects_power_outside_limits(
    battery_net,
    power,
    message,
):
    battery_net.storage.at[0, "p_mw"] = power

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError, match=message):
        read_battery_pack_inputs(battery_net, configs)


def test_read_battery_pack_inputs_rejects_negative_apparent_power(
    battery_net,
):
    battery_net.storage.at[0, "sn_mva"] = -0.01

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError, match="sn_mva must be >= 0"):
        read_battery_pack_inputs(battery_net, configs)


def test_read_battery_pack_inputs_rejects_min_reactive_power_above_max(
    battery_net,
):
    battery_net.storage.at[0, "min_q_mvar"] = 0.03
    battery_net.storage.at[0, "max_q_mvar"] = 0.02

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError, match="min_q_mvar exceeds max_q_mvar"):
        read_battery_pack_inputs(battery_net, configs)


@pytest.mark.parametrize(
    ("reactive_power", "message"),
    [(-0.03, "is below min_q_mvar"), (0.03, "exceeds max_q_mvar")],
)
def test_read_battery_pack_inputs_rejects_reactive_power_outside_limits(
    battery_net,
    reactive_power,
    message,
):
    battery_net.storage.at[0, "q_mvar"] = reactive_power

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError, match=message):
        read_battery_pack_inputs(battery_net, configs)


def test_read_battery_pack_inputs_rejects_initial_apparent_power_above_limit(
    battery_net,
):
    battery_net.storage.at[0, "p_mw"] = 0.05
    battery_net.storage.at[0, "q_mvar"] = 0.015
    battery_net.storage.at[0, "sn_mva"] = 0.05

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError, match="initial apparent power exceeds sn_mva"):
        read_battery_pack_inputs(battery_net, configs)


@pytest.mark.parametrize(
    "key, value",
    [
        ("nominal_voltage", 0.0),
        ("nominal_voltage", -1.0),
        ("nominal_voltage", np.nan),
        ("nominal_voltage", np.inf),
        ("ambient_temperature", 0.0),
        ("ambient_temperature", -1.0),
        ("ambient_temperature", np.nan),
        ("ambient_temperature", np.inf),
        ("initial_temperature", 0.0),
        ("initial_temperature", -1.0),
        ("initial_temperature", np.nan),
        ("initial_temperature", np.inf),
    ],
)
def test_read_battery_pack_inputs_rejects_invalid_physical_config_values(
    battery_net, key, value
):
    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
            "initial_temperature": 298.15,
        }
    }
    configs[0][key] = value

    with pytest.raises(ValueError):
        read_battery_pack_inputs(battery_net, configs)


def test_read_battery_pack_inputs_accepts_numpy_config_values(battery_net):
    configs = {
        0: {
            "nominal_voltage": np.float64(1300.0),
            "ambient_temperature": np.float64(298.15),
            "initial_temperature": np.float64(300.0),
        }
    }

    result = read_battery_pack_inputs(battery_net, configs)

    assert result[0].nominal_voltage == pytest.approx(1300.0)
    assert result[0].ambient_temperature == pytest.approx(298.15)
    assert result[0].initial_temperature == pytest.approx(300.0)


@pytest.mark.parametrize("column", ["bus", "max_e_mwh", "soc_percent"])
def test_read_battery_pack_inputs_rejects_missing_required_storage_values(
    battery_net, column
):
    battery_net.storage.at[0, column] = np.nan

    configs = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises(ValueError):
        read_battery_pack_inputs(battery_net, configs)


@pytest.mark.parametrize("value", ["invalid", None, object()])
def test_read_battery_pack_inputs_rejects_non_numeric_config_values(
    battery_net, value
):
    configs: dict[int, Any] = {
        0: {
            "nominal_voltage": value,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises((ValueError, TypeError)):
        read_battery_pack_inputs(battery_net, configs)


def test_read_battery_pack_inputs_defaults_initial_temperature_to_ambient(
    battery_net,
):
    configs: dict[int, Any] = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    result = read_battery_pack_inputs(battery_net, configs)

    assert result[0].initial_temperature == pytest.approx(298.15)


@pytest.mark.parametrize("value", ["invalid", object()])
def test_read_battery_pack_inputs_rejects_non_numeric_optional_storage_value(
    battery_net, value
):
    battery_net.storage["min_e_mwh"] = battery_net.storage["min_e_mwh"].astype(object)
    battery_net.storage.at[0, "min_e_mwh"] = value

    configs: dict[int, Any] = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
        }
    }

    with pytest.raises((ValueError, TypeError)):
        read_battery_pack_inputs(battery_net, configs)


@pytest.mark.parametrize("value", ["invalid", object()])
def test_read_battery_pack_inputs_rejects_non_numeric_initial_temperature(
    battery_net, value
):
    configs: dict[int, Any] = {
        0: {
            "nominal_voltage": 1300.0,
            "ambient_temperature": 298.15,
            "initial_temperature": value,
        }
    }

    with pytest.raises((ValueError, TypeError)):
        read_battery_pack_inputs(battery_net, configs)