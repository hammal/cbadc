import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from cbadc import Frontend, Samples, SwitchedCapacitor
from cbadc.circuit import _sc_phase_dynamics
from cbadc.noise import discrete_process_noise_cov, k_B

PARAMS = dict(gm=1e-3, Ro=1e9, Co=1e-12, R_on=100, thermal_noise=False)


@pytest.mark.parametrize("engine", ["numpy", "numba"])
@pytest.mark.parametrize("timing", ["delaying", "non_delaying"])
def test_two_phases_and_held_decisions(engine, timing):
    af = Frontend(
        [[1]], [[0.25, 0]], [[1]], dt=1e-6, discrete=True, input=Samples([2, -1, 0])
    )
    af.output_covariance = [[0.1]]
    circuit = SwitchedCapacitor(af, Cint=4e-12, timing=timing, **PARAMS)
    assert circuit.K == 2 and not circuit.discrete
    assert circuit.dt == af.dt / 2
    assert SwitchedCapacitor.simulate is Frontend.simulate
    assert not np.any(circuit.C[:, 1]) and not np.any(circuit.D[:, 1])
    np.testing.assert_array_equal(af.input[0].values[:, 0], [2, -1, 0])
    result = circuit.simulate(7, record=("x", "v"), engine=engine, verbose=False)
    np.testing.assert_allclose(
        result["x"][::2, 0, 0], [0, 0.5, 0.25, 0.25], rtol=2e-5, atol=2e-6
    )
    np.testing.assert_array_equal(result["v"][1::2], result["v"][::2][:-1])


@pytest.mark.parametrize("timing", ["delaying", "non_delaying"])
@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_phase_dynamics_against_independent_odes(timing, engine):
    af = Frontend(
        [[1]], [[0.25, 0]], [[1]], dt=4e-9, discrete=True, input=Samples([1, 0])
    )
    ci, cs, gm, ro, co, ron = 4e-12, 1e-12, 1e-4, 1e7, 1e-12, 200
    circuit = SwitchedCapacitor(
        af, Cint=ci, gm=gm, Ro=ro, Co=co, R_on=ron, timing=timing, thermal_noise=False
    )
    actual = circuit.simulate(3, record="x", engine=engine, verbose=False)["x"][:, :, 0]

    def sampling(_, state):
        v, s, p = state
        dv = (-gm * s - v / ro) / co
        drive = 1 if timing == "delaying" else 0
        return [dv, dv, (drive - p) / (2 * ron * cs)]

    def transfer(_, state):
        v, s, p = state
        drive = 0 if timing == "delaying" else -1
        current = (drive - s - p) / (2 * ron)
        dv = (-gm * s - v / ro + current) / co
        return [dv, dv + current / ci, current / cs]

    first = solve_ivp(sampling, (0, 2e-9), [0, 0, 0], rtol=1e-10, atol=1e-12)
    second = solve_ivp(transfer, (0, 2e-9), first.y[:, -1], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual[1], first.y[:, -1], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(actual[2], second.y[:, -1], rtol=1e-8, atol=1e-10)


def test_two_stage_and_feedback():
    af = Frontend(
        [[1, 0], [0.5, 1]],
        [[0.25, 0], [0, -0.25]],
        [[0, 1]],
        dt=1e-6,
        discrete=True,
        input=Samples([2, -1, 0]),
    )
    circuit = SwitchedCapacitor(af, Cint=4e-12, **PARAMS)
    actual = circuit.simulate(7, record="x", engine="numpy", verbose=False)["x"][
        ::2, :2
    ]
    ideal = af.simulate(4, record="x", engine="numpy", verbose=False)["x"]
    np.testing.assert_allclose(actual, ideal, rtol=5e-5, atol=1e-5)


def test_capacitance_mismatch_and_batch():
    af = Frontend(
        [[1, -0.5], [0.25, 1]], [[0.5, -0.25], [0, 0]], [[1, 0]], dt=1e-6, discrete=True
    )
    circuit = SwitchedCapacitor(
        af, Cint=[[1e-12, 1e-12], [2e-12, 1e-12]], C_design=1e-12, **PARAMS
    )
    assert circuit.Cs_A[0, 0, 0, 1] == pytest.approx(0.5e-12, abs=1e-20)
    assert circuit.polarity_A[0, 0, 0, 1] == -1
    np.testing.assert_allclose(circuit[1].Cs_A, circuit.Cs_A[1:2], atol=0)


def test_feedback_and_parasitic_capacitance():
    af = Frontend([[1]], [[0, -0.25]], [[1]], dt=1e-6, discrete=True)
    circuit = SwitchedCapacitor(af, Cint=4e-12, C_design=4e-12, Cp=1e-12, **PARAMS)
    result = circuit.simulate(3, record=("x", "v"), engine="numpy", verbose=False)
    assert result["v"][0, 0, 0] == 1
    assert result["x"][2, 0, 0] == pytest.approx(-0.2, rel=2e-5)


def test_slower_amplifier_reduces_first_transfer():
    af = Frontend([[1]], [[0.25, 0]], [[1]], dt=1e-8, discrete=True, input=Samples([1]))
    params = dict(Cint=4e-12, Ro=1e9, Co=1e-12, R_on=100, thermal_noise=False)
    fast = SwitchedCapacitor(af, gm=1e-2, **params)
    slow = SwitchedCapacitor(af, gm=1e-5, **params)
    x_fast = fast.simulate(3, record="x", engine="numpy", verbose=False)["x"][2, 0, 0]
    x_slow = slow.simulate(3, record="x", engine="numpy", verbose=False)["x"][2, 0, 0]
    assert abs(x_slow - 0.25) > abs(x_fast - 0.25)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_capacitance(value):
    af = Frontend([[1]], [[1, 0]], [[1]], dt=1e-6, discrete=True)
    with pytest.raises(ValueError, match="finite and positive"):
        SwitchedCapacitor(af, Cint=value, **PARAMS)


def test_reject_unsupported_models():
    af = Frontend([[1]], [[1, 0]], [[1]], dt=1e-6, discrete=True)
    with pytest.raises(TypeError):
        SwitchedCapacitor(af)
    with pytest.raises(ValueError, match="components must have K=1"):
        SwitchedCapacitor(af, Cint=[[[1e-12], [2e-12]]], **PARAMS)
    af.state_covariance = [[2e-10]]
    with pytest.raises(ValueError, match="discrete state covariance"):
        SwitchedCapacitor(af, **PARAMS)
    cyclic = Frontend([[[[1]], [[1]]]], [[1, 0]], [[1]], dt=1e-6, discrete=True)
    with pytest.raises(ValueError, match="K=1"):
        SwitchedCapacitor(cyclic, **PARAMS)


def test_phase_charge_and_switch_resistance():
    ci, cs, ron = 1e-12, np.array([0.5e-12]), 100.0
    (a1, b1), (a2, b2) = _sc_phase_dynamics(ci, cs, 1e-3, 1e9, 1e-12, ron)
    matrix = np.zeros((4, 4))
    matrix[:3, :3], matrix[:3, 3:] = a1, b1
    sampled = expm(matrix * (ron * cs[0])) @ [0, 0, 0, 1]
    assert sampled[0] == pytest.approx(1 - np.exp(-0.5))
    state, drive = np.array([0.4, 0.02, 0.7]), np.array([0.1])
    derivative = a2 @ state + b2 @ drive
    assert ci * (derivative[-2] - derivative[-1]) == pytest.approx(
        cs @ derivative[:1], abs=1e-18
    )


def test_switch_noise_sampling_and_temperature():
    af = Frontend([[1]], [[0.25, 0]], [[1]], dt=4e-9, discrete=True)
    params = dict(Cint=4e-12, gm=1e-4, Ro=1e7, Co=1e-12, R_on=200)
    sc = SwitchedCapacitor(af, temperature=300, **params)
    hotter = SwitchedCapacitor(af, temperature=600, **params)
    np.testing.assert_allclose(hotter.state_covariance, 2 * sc.state_covariance)
    cs = sc.Cs_B[0, 0, 0, 0]
    covariance = discrete_process_noise_cov(
        sc.A[0, 1], sc.state_covariance[0, 1], sc.dt
    )
    expected = k_B * 300 / cs * (1 - np.exp(-2 * sc.dt / (2 * 200 * cs)))
    assert covariance[2, 2] == pytest.approx(expected, rel=1e-8)
    # Transfer noise affects sampling capacitor and amplifier states together.
    assert sc.state_covariance[0, 0, 1, 2] != 0


@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_noise_simulates_and_comparator_holds(engine):
    af = Frontend([[1]], [[0.25, 0]], [[1]], dt=1e-6, discrete=True)
    sc = SwitchedCapacitor(
        af, gm=1e-3, Ro=1e9, Co=1e-12, R_on=100, comparator_input_noise_rms=0.1
    )
    assert sc.output_covariance[0, 0] == pytest.approx(0.01)
    result = sc.simulate(100, record=("x", "v"), engine=engine, verbose=False)
    assert np.std(result["x"][1::2, 2, 0]) > 0
    np.testing.assert_array_equal(result["v"][1::2], result["v"][::2])


def test_invalid_temperature():
    af = Frontend([[1]], [[1, 0]], [[1]], dt=1e-6, discrete=True)
    with pytest.raises(ValueError, match="temperature"):
        SwitchedCapacitor(af, temperature=0, **PARAMS)


def test_opamp_noise_intensity_and_batch():
    af = Frontend([[1]], [[0.25, 0]], [[1]], dt=4e-9, discrete=True)
    circuit = SwitchedCapacitor(
        af,
        Cint=4e-12,
        opamp_voltage_noise=[[1e-8], [2e-8]],
        opamp_current_noise=3e-15,
        **PARAMS,
    )
    voltage = (1e-3 * 1e-8 / 1e-12) ** 2 / 2
    current = (3e-15 / 4e-12) ** 2 / 2
    for phase in range(2):
        q = circuit.state_covariance[0, phase]
        np.testing.assert_allclose(
            q[:2, :2], [[voltage, voltage], [voltage, voltage + current]]
        )
        assert not np.any(q[2])
        assert circuit.state_covariance[1, phase, 0, 0] == pytest.approx(4 * voltage)
    np.testing.assert_allclose(circuit[1].opamp_voltage_noise, [[[2e-8]]])
    result = circuit.simulate(3, record="x", engine="numpy", verbose=False)
    assert np.isfinite(result["x"]).all()


@pytest.mark.parametrize("name", ["opamp_voltage_noise", "opamp_current_noise"])
def test_invalid_opamp_noise(name):
    af = Frontend([[1]], [[1, 0]], [[1]], dt=1e-6, discrete=True)
    with pytest.raises(ValueError, match=name):
        SwitchedCapacitor(af, **{name: -1}, **PARAMS)
