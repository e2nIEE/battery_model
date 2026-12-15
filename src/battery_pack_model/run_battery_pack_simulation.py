"""
Test script for battery pack simulations coupled to pandapower.
"""

from copy import deepcopy
import pandapower as pp
import pandas as pd

from battery_model.battery_parameters import BatteryParameters
from .battery_pack_config import battery_pack_configs
from .battery_pack_coupling import simulate_storage_from_excel, simulate_storage_from_net
from .battery_pack_initialization import calculate_battery_pack_parameters
from .battery_pack_paths import POWER_PROFILE_DIR


# Test 1: Active power setpoints per time step.
TIME_STEP = 15 * 60  # 15 min
NUM_STEPS = 4
POWER_SETPOINTS_MW = [0.005, 0.010, -0.005, -0.010]

# Test 2: Excel profile with a header row and power values in MW.
EXCEL_PROFILE_PATH = POWER_PROFILE_DIR / "p_mw.xlsx"


def create_network() -> tuple[pp.pandapowerNet, int]:
    """
    Creates a minimal pandapower network with six battery storages.

    Returns
    -------
    pp.pandapowerNet:
        pandapower net containing six storage elements.
    int:
        Storage index corresponding to battery_pack_configs.
    """
    storage_index = next(iter(battery_pack_configs))

    net = pp.create_empty_network()
    bus = int(pp.create_bus(net, vn_kv=0.4))
    pp.create_ext_grid(net, bus=bus)

    pp.create_storage(
        net,
        bus=bus,
        p_mw=0.005,
        max_e_mwh=0.05,
        min_e_mwh=0.0,
        max_p_mw=0.015,
        min_p_mw=-0.015,
        soc_percent=50.0,
        in_service=True,
        index=storage_index,
    )

    return net, storage_index


def print_storage_info(net, storage_index):
    params = BatteryParameters()

    battery_pack_params = calculate_battery_pack_parameters(
        energy=net.storage.at[storage_index, "max_e_mwh"] * 1e6,
        nominal_voltage=battery_pack_configs[storage_index]["nominal_voltage"],
        params=params,
    )

    nominal_capacity = (
        battery_pack_params.num_batteries_parallel * params.nominal_capacity
    )

    print("SOC range: 0 – 110 %")
    print(f"Original capacity: {nominal_capacity:.2f} Ah")


def print_storage_results(
    net: pp.pandapowerNet,
    storage_index: int,
) -> None:
    """
    Prints current storage power, state-of-charge and remaining capacity.
    """

    columns = [
        column
        for column in ["p_mw", "soc_percent", "remaining_capacity"]
        if column in net.storage.columns
    ]

    print(net.storage.loc[storage_index, columns].to_string())


def test_simulate_storage_from_net() -> None:
    """
    Tests successive simulation steps using power setpoints from net.storage.
    The same network is used for all steps to verify that battery states are retained between successive function calls.
    """

    print("\nTest 1: simulate_storage_from_net()")

    net, storage_index = create_network()

    print_storage_info(net, storage_index)

    for step_index in range(NUM_STEPS):
        print(f"\nTime step {step_index + 1}")

        # Set the requested power for all storage elements
        requested_power_mw = POWER_SETPOINTS_MW[step_index]

        net.storage.loc[storage_index, "p_mw"] = requested_power_mw

        # Simulate one time step
        simulate_storage_from_net(
            net=net,
            time_step=TIME_STEP,
        )

        print_storage_results(net, storage_index)


def test_simulate_storage_from_excel() -> None:
    """
    Tests simulation of an Excel power profile on a copied network.
    The original network must remain unchanged.
    """

    print("\nTest 2: simulate_storage_from_excel()")

    net, storage_index = create_network()
    original_storage = deepcopy(net.storage)

    print_storage_info(net, storage_index)

    updated_net = simulate_storage_from_excel(
        net=net,
        excel_path=EXCEL_PROFILE_PATH,
        time_step=TIME_STEP,
    )

    # Verify that the original network has not been modified
    pd.testing.assert_frame_equal(net.storage, original_storage)

    if updated_net is net:
        raise AssertionError("The returned network must be a copy.")

    print("\nOriginal network:")
    print_storage_results(net, storage_index)

    print("\nUpdated network:")
    print_storage_results(updated_net, storage_index)


"""
Run battery pack simulations.
"""

def main() -> None:
    test_simulate_storage_from_net()
    test_simulate_storage_from_excel()


if __name__ == "__main__":
    main()