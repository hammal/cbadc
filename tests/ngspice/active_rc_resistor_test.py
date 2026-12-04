"""Independent physical resistor/op-amp reference, not generated from ABCD.

The two single-ended inverting integrators below have explicit summing nodes,
feedback capacitors, three feedback/interstage resistors and two input
resistors. Component values are written directly into the reference circuit.
They equal the differential-equivalent values of ActiveRC. Native .noise
provides an independent check of both the branch inventory and noise levels.
"""

import numpy as np
import pytest
from scipy.linalg import solve_continuous_lyapunov

from cbadc.circuit import ActiveRC
from cbadc.frontend import Constant, Frontend

from . import spice


def _circuit(temperature=300.0, thermal_noise=True):
    ideal = Frontend(
        [[-4e4, 0], [-6e4, -3e4]],
        [[-2e4, 0], [-1e4, 0]],
        [[0.0, 1.0]],
        dt=2e-6,
        input=Constant(0.1),
    )
    return ActiveRC(
        ideal,
        Cint=[1e-10, 1.5e-10],
        Cp=[2e-11, 1e-11],
        C_design=[1e-10, 1.5e-10],
        gm=[1e-4, 1.2e-4],
        Ro=[1e6, 2e6],
        Co=[2e-10, 3e-10],
        temperature=temperature,
        thermal_noise=thermal_noise,
    )


def _reference(analysis, temperature=300.0):
    # x0/x1 are outputs, x2/x3 are inverting summing nodes.
    # Rop represents the characterized active output impedance, so its
    # intrinsic noise is excluded. External resistors use native Johnson noise.
    return f"""* Hand-written two-op-amp resistor network
.options reltol=1e-8 abstol=1e-18 vntol=1e-12 chgtol=1e-22
.temp {temperature - 273.15}
Vu u 0 dc 0.1 ac 1
Vv v0 0 dc 0
Cint0 x0 x2 1e-10
Cp0 x0 x2 2e-11
Cop0 x0 0 2e-10
Rop0 x0 0 1e6 noisy=0
Gamp0 x0 0 x2 0 1e-4
Rf0 x0 x2 250000
Ru0 u x2 500000
Cint1 x1 x3 1.5e-10
Cp1 x1 x3 1e-11
Cop1 x1 0 3e-10
Rop1 x1 0 2e6 noisy=0
Gamp1 x1 0 x3 0 1.2e-4
R10 x0 x3 111111.11111111111
Rf1 x1 x3 222222.22222222222
Ru1 u x3 666666.6666666666
{analysis}
.end
"""


def test_hand_written_resistor_network_matches_transient():
    """Finite-gain source loading is checked against an independent circuit."""
    circuit = _circuit(thermal_noise=False)
    size = 192
    initial = np.array([0.2, -0.1, 0.01, -0.02])
    analysis = f""".ic v(x0)=0.2 v(x1)=-0.1 v(x2)=0.01 v(x3)=-0.02
.control
set filetype=ascii
set wr_vecnames
set wr_singlescale
tran {circuit.dt / 8} {size * circuit.dt} 0 {circuit.dt / 256} uic
wrdata tran.dat v(x0) v(x1) v(x2) v(x3) v(v0)
quit
.endc"""
    tran = spice.run(_reference(analysis))
    expected = circuit.simulate(size, x0=initial, record="x", verbose=False)["x"][
        :, :, 0
    ]
    observed = spice.states(tran, circuit.N, circuit.dt, size)
    np.testing.assert_allclose(observed[1:], expected[1:], atol=2e-6, rtol=2e-5)
    generated = spice.run(circuit.netlist(size, initial))
    np.testing.assert_allclose(
        spice.states(generated, circuit.N, circuit.dt, size)[1:],
        expected[1:],
        atol=2e-6,
        rtol=2e-5,
    )


@pytest.mark.parametrize("temperature", [250.0, 400.0])
@pytest.mark.parametrize("output", [0, 1])
def test_native_resistor_noise_spectrum_and_integral(temperature, output):
    """Ngspice computes noise from physical resistors, without cbadc sources."""
    analysis = f""".control
set filetype=ascii
set wr_vecnames
set wr_singlescale
noise v(x{output}) Vu dec 100 0.1 1e9
setplot noise1
wrdata tran.dat onoise_spectrum
quit
.endc"""
    data = spice.run(_reference(analysis, temperature))
    frequency, amplitude_density = data.T
    circuit = _circuit(temperature)
    A, Q = circuit.A[0, 0], circuit.state_covariance[0, 0]
    response = np.linalg.inv(2j * np.pi * frequency[:, None, None] * np.eye(4) - A)
    row = response[:, output, :]
    psd = 2 * np.einsum("fi,ij,fj->f", row, Q, row.conj()).real
    np.testing.assert_allclose(amplitude_density**2, psd, rtol=2e-6)
    variance = solve_continuous_lyapunov(A, -Q)[output, output]
    assert np.trapezoid(amplitude_density**2, frequency) == pytest.approx(
        variance, rel=5e-4
    )


def test_generated_branch_noise_matches_native_reference_variance():
    """Transient sources at both resistor terminals recover the native PSD."""
    circuit = _circuit()
    expected = np.diag(
        solve_continuous_lyapunov(circuit.A[0, 0], -circuit.state_covariance[0, 0])
    )
    size, warmup = 8192, 512
    tran = spice.run(circuit.netlist(size, seed=41))
    observed = spice.states(tran, circuit.N, circuit.dt, size)[warmup:]
    np.testing.assert_allclose(np.var(observed, axis=0), expected, rtol=0.15)


@pytest.mark.parametrize("thermal_noise", [False, True])
def test_inherited_noise_is_added_once_after_batch_selection(thermal_noise):
    """Inherited derivative noise needs currents at both capacitor terminals."""
    ideal = Frontend([[-4e4]], [[-2e4, 0]], [[1.0]], dt=2e-6)
    ideal.state_covariance = np.array([[[[1e-6]]], [[[2e-6]]]])
    circuit = ActiveRC(
        ideal,
        Cint=[[1e-10], [1.2e-10]],
        C_design=1e-10,
        gm=1e-4,
        Ro=1e6,
        Co=2e-10,
        thermal_noise=thermal_noise,
    )[1]
    netlist = circuit.netlist(4096, seed=37)
    assert "Bwn0p" in netlist and "Bwn1p" in netlist
    tran = spice.run(netlist)
    expected = np.diag(
        solve_continuous_lyapunov(circuit.A[0, 0], -circuit.state_covariance[0, 0])
    )
    observed = spice.states(tran, circuit.N, circuit.dt, 4096)[256:]
    np.testing.assert_allclose(np.var(observed, axis=0), expected, rtol=0.2)
