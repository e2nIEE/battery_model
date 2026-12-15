"""
Additional physical parameters for battery packs.
"""

battery_pack_configs: dict[int, dict[str, float]] = {
    0: {
        "nominal_voltage": 1300.0,       # V, DC battery pack voltage
        "ambient_temperature": 298.15,   # K
        # "initial_temperature": 298.15,  # K, optional
    },
}
