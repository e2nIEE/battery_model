from battery_pack_model.battery_pack_config import battery_pack_configs


def test_battery_pack_configs_contains_expected_configuration():
    assert 0 in battery_pack_configs

    config = battery_pack_configs[0]

    assert config["nominal_voltage"] == 1300.0
    assert config["ambient_temperature"] == 298.15


def test_battery_pack_configs_values_are_floats():
    for config in battery_pack_configs.values():
        for value in config.values():
            assert isinstance(value, float)