import numpy as np
import pytest

from cbadc.frontend import Constant, DAC, Frontend, Samples


def test_edge_discretizations_use_successive_edge_errors():
    af = Frontend(A=[[0]], B=[[1, 0]], C=[[1]], dt=1, input=Constant(1))
    maps, indices = af._edge_discretizations([-0.1, 0.1])
    for index, period in zip(indices, [1.2, 0.8, 0.9]):
        dz = maps[index]
        assert dz.dt == pytest.approx(period)
        # The input source is part of the augmented transition.
        assert dz.ABCD[0, 0, 0, 1] == pytest.approx(period)


def test_edge_discretizations_reject_invalid_timing():
    af = Frontend(A=[[0]], B=[[0]], C=[[1]], dt=1)
    with pytest.raises(ValueError, match="positive intervals"):
        af._edge_discretizations([-1, 1])


@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_jitter_simulation_advances_source_and_time(engine):
    af = Frontend(A=[[0]], B=[[1, 0]], C=[[1]], dt=1, input=Constant(1))
    out = af.simulate(5, record=("x", "t", "u"), engine=engine,
                      verbose=False, edge_errors=[-0.1, 0.1])
    expected = [0, 0.9, 2.1, 2.9, 4.1]
    np.testing.assert_allclose(out["t"], expected)
    np.testing.assert_allclose(out["x"][:, 0, 0], expected)
    np.testing.assert_allclose(out["u"][:, 0, 0], 1)


def test_jitter_noise_and_cyclic_phases_agree_between_engines():
    af = Frontend(A=[[0]], B=[[0]], C=[[1]], dt=1).with_trigger(2)
    af.state_covariance = [[0.25]]
    kwargs = dict(size=30, record=("x", "y", "v", "t", "y_hat"), verbose=False,
                  edge_errors=[-0.1, 0.1, 0.05], seed=7)
    numpy_result = af.simulate(engine="numpy", **kwargs)
    numba_result = af.simulate(engine="numba", **kwargs)
    for key in numpy_result:
        np.testing.assert_allclose(numpy_result[key], numba_result[key])


def test_jitter_repeats_across_different_frontend_period():
    af = Frontend(A=[[0]], B=[[1, 0]], C=[[1]], dt=1, input=Constant(1))
    af = af.with_trigger(2)
    out = af.simulate(9, record=("x", "t", "v"), engine="numpy", verbose=False,
                      edge_errors=[-0.1, 0.1, 0.05])
    expected = np.arange(9, dtype=float)
    expected[1:] += np.resize([-0.1, 0.1, 0.05], 8)
    np.testing.assert_allclose(out["t"], expected)
    np.testing.assert_allclose(out["x"][:, 0, 0], expected)
    np.testing.assert_array_equal(out["v"][1::2], out["v"][0:-1:2])


def test_zero_edge_error_matches_nominal_with_noise():
    af = Frontend(A=[[0]], B=[[0]], C=[[1]], dt=1)
    af.state_covariance = [[0.25]]
    kwargs = dict(size=20, record=("x", "v", "t"), engine="numpy", verbose=False)
    nominal = af.simulate(**kwargs)
    jitter = af.simulate(**kwargs, edge_errors=[0])
    for key in nominal:
        np.testing.assert_allclose(nominal[key], jitter[key])


def test_jitter_integrates_sampled_inputs_over_selected_interval():
    af = Frontend(A=[[0]], B=[[1, 0]], C=[[1]], dt=1, input=Samples([1, 2]))
    result = af.simulate(4, record="x", engine="numpy", verbose=False,
                         edge_errors=[-0.1, 0.1])
    np.testing.assert_allclose(result["x"][:, 0, 0], [0, 0.9, 3.3, 4.1])


@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_long_sampled_pulses_follow_starting_period(engine):
    values = np.array([1.0, 2.0, -1.0, 0.5])
    samples = Samples(values).with_window(0.25, 1.5)
    af = Frontend(A=[[0]], B=[[1, 0]], C=[[1]], dt=1, input=samples)
    result = af.simulate(12, record=("x", "t"), engine=engine, verbose=False,
                         edge_errors=[-0.1, 0.1, 0.05])
    times = result["t"]
    expected = np.zeros(len(times))
    for i, t in enumerate(times):
        for j in range(i):
            duration = times[j + 1] - times[j]
            start = times[j] + 0.25 * duration
            stop = times[j] + 1.75 * duration
            expected[i] += values[j % len(values)] * max(0, min(t, stop) - start)
    # Startup uses the cyclic history even for the first pulse; compare the
    # subsequent increments so an integrator's retained offset does not hide it.
    np.testing.assert_allclose(np.diff(result["x"][3:, 0, 0]), np.diff(expected[3:]))


def test_long_sampled_pulse_at_comparator_edge():
    values = np.array([1.0, 2.0, -1.0, 0.5])
    samples = Samples(values).with_window(0.25, 1.5)
    af = Frontend(A=[[0]], B=[[0, 0]], C=[[0]], D=[[1, 0]], dt=1, input=samples)
    result = af.simulate(12, record=("y", "t"), engine="numpy", verbose=False,
                         edge_errors=[-0.1, 0.1, 0.05])
    times = result["t"]
    expected = np.zeros(len(times))
    for i, t in enumerate(times):
        for j in range(i):
            duration = times[j + 1] - times[j]
            age = t - times[j]
            if 0.25 * duration <= age < 1.75 * duration:
                expected[i] += values[j % len(values)]
    np.testing.assert_allclose(result["y"][3:, 0, 0], expected[3:])


def test_long_dac_pulses_follow_starting_period():
    af = Frontend(A=[[0]], B=[[1]], C=[[1]], dt=1,
                  dac=DAC(Constant(1), window=(0.25, 1.5)))
    result = af.simulate(12, record=("x", "t", "v"), engine="numpy", verbose=False,
                         edge_errors=[-0.1, 0.1, 0.05])
    times, values = result["t"], result["v"][:, 0, 0]
    expected = np.zeros(len(times))
    for i, t in enumerate(times):
        for j in range(i):
            duration = times[j + 1] - times[j]
            start = times[j] + 0.25 * duration
            stop = times[j] + 1.75 * duration
            expected[i] += values[j] * max(0, min(t, stop) - start)
    np.testing.assert_allclose(np.diff(result["x"][3:, 0, 0]), np.diff(expected[3:]))
