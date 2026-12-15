import numpy as np

from battery_model.current_profiles import FileCurrent, ConstantCurrent, SquareWaveCurrent


def test_constant_current_returns_same_value_for_all_times():
    profile = ConstantCurrent(current=3.5)

    assert profile(0.0) == 3.5
    assert profile(10.0) == 3.5
    assert profile(123.456) == 3.5


def test_constant_current_returns_negative_current():
    profile = ConstantCurrent(current=-3.5)

    assert profile(0.0) == -3.5
    assert profile(10.0) == -3.5


def test_square_wave_current_switches_at_duty_cycle():
    profile = SquareWaveCurrent(amplitude=4.0, offset=1.0, period=10.0, duty_cycle=50.0)

    assert profile(0.0) == 3.0
    assert profile(4.9) == 3.0
    assert profile(5.0) == -1.0
    assert profile(9.9) == -1.0
    assert profile(10.0) == 3.0


def test_square_wave_current_respects_offset_and_sampling_boundaries():
    profile = SquareWaveCurrent(amplitude=2.0, offset=-1.0, period=8.0, duty_cycle=25.0)

    high = 0.0
    low = -2.0

    assert profile(0.0) == high
    assert profile(1.9) == high
    assert profile(2.0) == low
    assert profile(7.9) == low
    assert profile(8.0) == high


def test_file_current_interpolates_between_measurement_points():
    profile = FileCurrent(time=np.array([0.0, 10.0, 20.0]), current=np.array([1.0, 3.0, 5.0]))

    assert np.isclose(profile(5.0), 2.0)
    assert np.isclose(profile(15.0), 4.0)


def test_file_current_repeats_profile_periodically():
    profile = FileCurrent(time=np.array([0.0, 10.0, 20.0]), current=np.array([1.0, 3.0, 5.0]))

    assert np.isclose(profile(5.0), profile(25.0))
    assert np.isclose(profile(10.0), profile(30.0))


def test_file_current_starts_at_first_measurement_time():
    profile = FileCurrent(time=np.array([5.0, 15.0, 25.0]), current=np.array([1.0, 3.0, 5.0]))

    assert np.isclose(profile(5.0), 1.0)


def test_file_current_from_file(tmp_path):
    file_path = tmp_path / "current_profile.csv"

    file_path.write_text(
        "time,current\n"
        "0.0,1.0\n"
        "10.0,3.0\n"
        "20.0,5.0\n",
        encoding="utf-8",
    )

    profile = FileCurrent.from_file(file_path)

    assert np.allclose(profile.time, [0.0, 10.0, 20.0])
    assert np.allclose(profile.current, [1.0, 3.0, 5.0])
    assert np.isclose(profile(5.0), 2.0)