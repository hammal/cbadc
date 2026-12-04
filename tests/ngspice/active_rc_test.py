"""Validate resistor-connected active-RC circuits against ngspice."""

import numpy as np
import pytest

from cbadc.circuit import ActiveRC
from cbadc.frontend import DAC, Constant, Frontend

from . import spice


@pytest.mark.parametrize("Ro", [1e7, np.inf])
def test_active_rc_states_and_decisions_match_ngspice(Ro):
    """Feedback Cint/Co and resistor connections reproduce augmented ABCD.

    Start both solvers at the same nonzero ``[x; s]`` state, then compare the
    output/summing voltages at clock edges and decisions between edges.
    """
    af = Frontend(
        [[-1e5]],
        [[1e5, -1e5]],
        [[1.0]],
        dt=1e-5,
        input=Constant(0.3),
        dac=DAC(Constant(1.0)),
    )
    rc = ActiveRC(
        af,
        Cint=1e-10,
        Cp=0.2e-10,
        C_design=1e-10,
        gm=1e-4,
        Ro=Ro,
        Co=1e-10,
        thermal_noise=False,
    )
    size, x0 = 48, np.array([0.2, 0.0])
    tran = spice.run(rc.netlist(size, x0))
    states = spice.states(tran, rc.N, rc.dt, size)
    decisions = spice.decisions(tran, rc.N, rc.M, rc.dt, size)
    sim = rc.simulate(size, x0=x0, record=("x", "v"), verbose=False)
    # Ngspice's first saved point follows t=0; compare actual clock edges.
    np.testing.assert_allclose(states[1:], sim["x"][1:, :, 0], atol=2e-3, rtol=0)
    np.testing.assert_array_equal(decisions, sim["v"][:, :, 0])


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("window", [(0.0, 1.0), (0.25, 1.0), (0.0, 0.5)])
def test_interstage_resistor_polarity_loading_and_dac_windows(sign, window):
    """Crossed/straight pairs implement both signs without interstage buffers."""
    af = Frontend(
        [[-1e5, sign * 0.3e5], [-0.4e5, -0.9e5]],
        [[1e5, -1e5], [0.5e5, -0.7e5]],
        [[1.0, 0.2]],
        dt=1e-5,
        input=Constant(0.15),
        dac=DAC(Constant(1.0), window=window),
    )
    circuit = ActiveRC(
        af,
        Cint=[1e-10, 1.2e-10],
        Cp=0.1e-10,
        C_design=1e-10,
        gm=[1e-3, 0.8e-3],
        Ro=1e6,
        Co=1e-10,
        thermal_noise=False,
    )
    size, initial = 64, [0.1, -0.2, 0.003, -0.002]
    netlist = circuit.netlist(size, initial)
    assert not any(
        line.startswith(("Gax", "Gu", "Gd")) for line in netlist.splitlines()
    )
    assert f"Ra0_1p o1{'p' if sign < 0 else 'm'} s0p" in netlist
    tran = spice.run(netlist)
    expected = circuit.simulate(size, x0=initial, record=("x", "v"), verbose=False)
    np.testing.assert_allclose(
        spice.states(tran, circuit.N, circuit.dt, size)[1:],
        expected["x"][1:, :, 0],
        atol=2e-5,
    )
    np.testing.assert_array_equal(
        spice.decisions(tran, circuit.N, circuit.M, circuit.dt, size),
        expected["v"][:, :, 0],
    )
