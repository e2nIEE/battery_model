from dataclasses import dataclass


@dataclass
class StorageControllerBoundaries:
    critical_undervoltage_pu: float = 0.9985
    undervoltage_pu: float = 0.9999
    overvoltage_pu: float = 1.001
    critical_overvoltage_pu: float = 1.005
    minimum_discharge_soc_percent: float = 10.0
    high_discharge_soc_percent: float = 30.0
    reduced_charge_soc_percent: float = 90.0
    maximum_charge_soc_percent: float = 100.0

    pv_power_difference_mw: float = 0.0
    pv_minimum_discharge_soc_percent: float = 10.0
    pv_maximum_charge_soc_percent: float = 95.0

    peak_shaving_load_quantile: float=0.9
    peak_shaving_sgen_quantile: float = 0.9
    peak_shaving_power_difference_mw: float = 0.0
