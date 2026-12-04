"""Physical gmC and active-RC realizations preserve their component equations."""

import numpy as np
import pytest

from cbadc.circuit import ActiveRC, GmC
from cbadc.frontend import Frontend
from cbadc.noise import k_B


def _assert_resistor_kcl(rc, af, j=0, k=0):
    """Stamp each passive branch independently, then check nodal KCL."""
    N = af.N
    M, H = np.zeros((2, 2 * N, 2 * N))
    U = np.zeros((2 * N, af.L + af.M))

    def component(name, n):
        value = getattr(rc, name)
        return value[j % value.shape[0], k % value.shape[1], n]

    for n in range(N):
        b = np.eye(2 * N)[n] - np.eye(2 * N)[N + n]
        M += component("Ctot", n) * np.outer(b, b)
        M[n, n] += component("Co", n)
        H[n, n] -= 1 / component("Ro", n)
        H[n, N + n] -= component("gm", n)
        for col, coefficient in enumerate(
            af.A[j % af.A.shape[0], k % af.A.shape[1], n]
        ):
            g = component("C_design", n) * abs(coefficient)
            b = np.eye(2 * N)[N + n] + np.sign(coefficient) * np.eye(2 * N)[col]
            H -= g * np.outer(b, b)
        for col, coefficient in enumerate(
            af.B[j % af.B.shape[0], k % af.B.shape[1], n]
        ):
            H[N + n, N + n] -= component("C_design", n) * abs(coefficient)
            U[N + n, col] -= component("C_design", n) * coefficient
    np.testing.assert_allclose(rc.capacitance_matrix[j, k], M)
    # Tiny conductances coexist with a much larger gm in high-gain cases.
    np.testing.assert_allclose(M @ rc.A[j, k], H, rtol=2e-7, atol=1e-18)
    np.testing.assert_allclose(M @ rc.B[j, k], U, rtol=2e-7, atol=1e-18)


def test_gmc_realization_and_single_conversion():
    """Fixed transconductances survive added capacitance and output leakage."""
    af = Frontend(
        [[-2.0, 1.0], [0.0, -3.0]],
        [[1.0, -1.0, 0.0], [0.0, 0.0, -2.0]],
        np.eye(2),
        dt=0.1,
        D_hat=[[0.25, 0.5]],
    )
    assert not hasattr(af, "netlist")
    gmc = GmC(af, Cint=[2e-12, 3e-12], Cp=[1e-12, 0], Ro=[1e6, np.inf])
    explicit = GmC(
        af,
        Cint=[2e-12, 3e-12],
        Cp=[1e-12, 0],
        Ro=[1e6, np.inf],
        C_design=[2e-12, 3e-12],
    )
    np.testing.assert_array_equal(gmc.A, explicit.A)
    np.testing.assert_array_equal(gmc.B, explicit.B)
    np.testing.assert_array_equal(gmc.gm_A, explicit.gm_A)
    np.testing.assert_array_equal(gmc.gm_B, explicit.gm_B)
    scale = np.array([2 / 3, 1])
    np.testing.assert_allclose(
        gmc.A[0, 0], scale[:, None] * af.A[0, 0] - np.diag([1 / (3e-12 * 1e6), 0])
    )
    np.testing.assert_allclose(gmc.B[0, 0], scale[:, None] * af.B[0, 0])
    af.C[0, 0, 0, 0] = 5.0
    assert gmc.C[0, 0, 0, 0] == 1.0
    af.D_hat[0, 0, 0, 0] = 9.0
    assert gmc.D_hat[0, 0, 0, 0] == 0.25
    with pytest.raises(ValueError, match="not another circuit realization"):
        GmC(gmc)


def test_gmc_needs_continuous_time():
    """Physical C and R cannot wrap an already discrete step map."""
    af = Frontend([[1.0]], [[0.0, 0.0]], [[1.0]], dt=1.0, discrete=True)
    with pytest.raises(ValueError, match="continuous-time"):
        GmC(af)


def test_gmc_batch_member_keeps_its_transconductance():
    """Selecting ``j`` carries the same physical gm and realized ``A`` row."""
    af = Frontend(np.array([[[[-1.0]]], [[[-2.0]]]]), [[0.0, -1.0]], [[1.0]], dt=0.1)
    gmc = GmC(af, Cint=2e-12)
    member = gmc[1]
    np.testing.assert_array_equal(member.A[0], gmc.A[1])
    np.testing.assert_array_equal(member.gm_A[0], gmc.gm_A[1])
    with pytest.raises(ValueError, match="not another circuit realization"):
        GmC(member)


def test_gmc_nominal_parasitic_compensation_and_signed_mismatch():
    """Fixed gm follows design C; actual C changes both A and B by 1/Ctot."""
    A = np.array([[[-2.0, 1.0], [0.5, -3.0]], [[-4.0, 2.0], [1.0, -6.0]]])
    B = np.array(
        [[[1.0, -1.0, 0.0], [0.0, 2.0, -2.0]], [[2.0, -2.0, 0.0], [0.0, 4.0, -4.0]]]
    )
    af = Frontend(A, B, np.eye(2), dt=0.1)
    Cint_nominal = np.array([2e-12, 3e-12])
    Cp_nominal = np.array([0.4e-12, 0.6e-12])
    C_design = Cint_nominal + Cp_nominal
    Ro = np.array([1e6, 2e6])
    nominal = GmC(af, Cint=Cint_nominal, Cp=Cp_nominal, C_design=C_design, Ro=Ro)
    leakage = np.diag(1 / (Ro * C_design))
    np.testing.assert_allclose(nominal.A[0], af.A[0] - leakage)
    np.testing.assert_allclose(nominal.B[0], af.B[0])

    # Both signs of component deviation appear in each batch and phase.
    delta_int = np.array(
        [
            [[0.2e-12, -0.2e-12], [-0.1e-12, 0.1e-12]],
            [[-0.2e-12, 0.2e-12], [0.1e-12, -0.1e-12]],
        ]
    )
    delta_p = np.array(
        [
            [[-0.1e-12, 0.1e-12], [0.1e-12, -0.1e-12]],
            [[0.1e-12, -0.1e-12], [-0.1e-12, 0.1e-12]],
        ]
    )
    actual = GmC(
        af,
        Cint=Cint_nominal + delta_int,
        Cp=Cp_nominal + delta_p,
        C_design=C_design,
    )
    scale = C_design / actual.Ctot
    np.testing.assert_allclose(actual.A, scale[..., :, None] * af.A)
    np.testing.assert_allclose(actual.B, scale[..., :, None] * af.B)
    np.testing.assert_array_equal(actual.gm_A[0], actual.gm_A[1])
    np.testing.assert_array_equal(actual.gm_B[0], actual.gm_B[1])
    member = actual[1]
    for name in ("Cint", "Cp", "C_design", "Ctot", "Ro", "gm_A", "gm_B"):
        original = getattr(actual, name)
        np.testing.assert_array_equal(
            getattr(member, name)[0], original[1 % len(original)]
        )
    np.testing.assert_array_equal(member.A[0], actual.A[1])
    np.testing.assert_array_equal(member.B[0], actual.B[1])


def test_gmc_batch_components_and_netlist_use_selected_actual_values():
    """A selected Monte Carlo sample keeps its own capacitor and resistance."""
    af = Frontend([[-2.0]], [[1.0, -1.0]], [[1.0]], dt=0.1)
    gmc = GmC(
        af,
        Cint=np.array([[2e-12], [2.2e-12]]),
        Cp=np.array([[0.4e-12], [0.5e-12]]),
        Ro=np.array([[1e6], [2e6]]),
        C_design=2.4e-12,
    )
    assert (gmc.J, gmc.K) == (2, 1)
    np.testing.assert_array_equal(gmc.gm_A[0], gmc.gm_A[1])
    np.testing.assert_array_equal(gmc.gm_B[0], gmc.gm_B[1])
    selected = gmc[1]
    netlist = selected.netlist(2)
    assert f"Cx0 x0 0 {float(gmc.Ctot[1, 0, 0])!r}" in netlist
    assert "Rx0 x0 0 2000000.0" in netlist
    assert f"Gax0_0 0 x0 x0 0 {float(gmc.gm_A[1, 0, 0, 0])!r}" in netlist


def test_gmc_rejects_nonphysical_capacitances():
    """Signed mismatch is allowed only while actual components stay valid."""
    af = Frontend([[-1.0]], [[1.0, -1.0]], [[1.0]], dt=0.1)
    with pytest.raises(ValueError, match="Cint must be finite and positive"):
        GmC(af, Cint=0.0)
    with pytest.raises(ValueError, match="Cp must be finite and nonnegative"):
        GmC(af, Cp=-0.1e-12)
    with pytest.raises(ValueError, match="C_design must be finite and positive"):
        GmC(af, C_design=0.0)


def test_active_rc_two_pole_equations_and_frontend_settings():
    """Cint and the op-amp pole produce the stated 2N-state ABCD model."""
    af = Frontend(
        [[-2.0, 1.0], [0.0, -3.0]],
        [[1.0, -1.0, 0.0], [0.0, 0.0, -2.0]],
        np.eye(2),
        dt=0.1,
        C_hat=[[-1.0, 0.0]],
        D_hat=[[0.25, 0.5]],
    )
    af.state_covariance = np.diag([1e-6, 2e-6])
    af.state_min = [-1.0, -2.0]
    af.slew_rate = [3.0, 4.0]
    rc = ActiveRC(
        af,
        Cint=[2e-12, 3e-12],
        gm=[2e-3, 3e-3],
        Ro=1e6,
        Co=1e-12,
        omega_u=[5.0, 6.0],
        thermal_noise=False,
    )
    _assert_resistor_kcl(rc, af)
    np.testing.assert_allclose(rc.R_A[0, 0], [[2.5e11, 5e11], [np.inf, 1 / 9e-12]])
    np.testing.assert_allclose(
        rc.R_B[0, 0], [[5e11, 5e11, np.inf], [np.inf, np.inf, 1 / 6e-12]]
    )
    np.testing.assert_array_equal(rc.C[0, 0, :, :2], af.C[0, 0])
    np.testing.assert_array_equal(rc.C_hat[0, 0, :, :2], af.C_hat[0, 0])
    np.testing.assert_array_equal(rc.D_hat, af.D_hat)
    np.testing.assert_array_equal(
        rc.state_covariance[0, 0, :2, :2], af.state_covariance[0, 0]
    )
    np.testing.assert_array_equal(rc.state_min, [-1.0, -2.0, -np.inf, -np.inf])
    np.testing.assert_array_equal(rc.slew_rate[:2], af.slew_rate)
    np.testing.assert_allclose(rc.R_int, 1 / (rc.omega_u * rc.C_design))
    np.testing.assert_allclose(rc.GBWP, rc.gm / (2 * np.pi * rc.Co))
    with pytest.raises(ValueError, match="not another circuit realization"):
        ActiveRC(rc, 1e-12, 1e-3, 1e6, 1e-12)
    with pytest.raises(ValueError, match="not another circuit realization"):
        GmC(rc)


def test_active_rc_low_frequency_limit_and_netlist():
    """A fast, high-gain op-amp approaches the ideal transfer function."""
    af = Frontend([[-2.0]], [[1.0, -1.0]], [[1.0]], dt=0.1)
    rc = ActiveRC(af, Cint=2e-12, gm=1e-3, Ro=1e9, Co=1e-14, omega_u=2.0)
    jw = np.array([0.1j, 1.0j])
    _, ideal = af.transfer_function(jw, input_index=0)
    _, realized = rc.transfer_function(jw, input_index=0)
    np.testing.assert_allclose(realized, ideal, rtol=1e-4)
    netlist = rc.netlist(2)
    assert "Cint0p o0p s0p 4e-12" in netlist
    assert "Cop0p o0p 0 2e-14" in netlist
    assert "Rop0p o0p 0 500000000.0 noisy=0" in netlist
    assert "Ra0_0p o0p s0p 125000000000.0" in netlist
    assert "Rb0_0p u0m s0p 250000000000.0" in netlist
    assert "Rb0_1p d0p s0p 250000000000.0" in netlist
    assert not any(
        line.startswith(("Gax", "Gu", "Gd", "Gxp")) for line in netlist.splitlines()
    )
    assert "wrdata tran.dat v(x0) v(x1) v(v0)" in netlist


def test_active_rc_infinite_ro_removes_only_output_conductance():
    """Infinite gain retains the op-amp capacitance and resistor loading."""
    af = Frontend([[0.0]], [[1.0, -1.0]], [[1.0]], dt=0.1)
    gm, Co, omega_u = 1e-3, 1e-12, 2.0
    common = dict(Cint=2e-12, gm=gm, Co=Co, omega_u=omega_u)
    finite = ActiveRC(af, Ro=1e6, **common)
    infinite = ActiveRC(af, Ro=np.inf, **common)

    _assert_resistor_kcl(finite, af)
    _assert_resistor_kcl(infinite, af)
    # Open-loop infinite gain does not remove the two input resistors.
    poles = np.sort(np.real(np.linalg.eigvals(infinite.A[0, 0])))
    assert poles[0] < 0
    assert poles[1] == pytest.approx(0, abs=1e-8)
    assert "Rop0p" in finite.netlist(2)
    assert "Rop0p" not in infinite.netlist(2)
    np.testing.assert_array_equal(finite.R_B, infinite.R_B)


def test_active_rc_fixed_resistor_with_capacitance_mismatch():
    """Both signs of mismatch alter the integrator rate, not its resistor."""
    af = Frontend([[-2.0]], [[1.0, -1.0]], [[1.0]], dt=0.1)
    C_design = 2.5e-12  # nominal Cint + nominal Cp
    common = dict(gm=1e-3, Ro=1e6, Co=1e-12, omega_u=2.0)
    nominal = ActiveRC(af, Cint=2e-12, Cp=0.5e-12, C_design=C_design, **common)
    baseline = ActiveRC(af, Cint=C_design, **common)
    np.testing.assert_array_equal(nominal.A, baseline.A)
    np.testing.assert_array_equal(nominal.B, baseline.B)

    actual = ActiveRC(
        af,
        Cint=np.array([[1.8e-12], [2e-12], [2.2e-12]]),
        Cp=np.array([[0.4e-12], [0.5e-12], [0.6e-12]]),
        C_design=C_design,
        **common,
    )
    assert (actual.J, actual.K) == (3, 1)
    np.testing.assert_allclose(actual.R_int, np.broadcast_to(nominal.R_int, (3, 1, 1)))
    for j in range(actual.J):
        _assert_resistor_kcl(actual, af, j)
    np.testing.assert_array_equal(
        actual.R_A, np.broadcast_to(nominal.R_A, actual.R_A.shape)
    )
    np.testing.assert_array_equal(
        actual.R_B, np.broadcast_to(nominal.R_B, actual.R_B.shape)
    )
    assert not np.array_equal(actual.A[0], actual.A[2])
    selected = actual[2]
    for name in (
        "Cint",
        "Cp",
        "C_design",
        "Ctot",
        "R_int",
        "DC_gain",
        "R_A",
        "R_B",
        "G_A",
        "G_B",
        "capacitance_matrix",
    ):
        original = getattr(actual, name)
        np.testing.assert_array_equal(
            getattr(selected, name)[0], original[2 % len(original)]
        )
    netlist = selected.netlist(2)
    assert f"Cint0p o0p s0p {float(2 * actual.Cint[2, 0, 0])!r}" in netlist
    assert f"Cp0p o0p s0p {float(2 * actual.Cp[2, 0, 0])!r}" in netlist


def test_active_rc_batched_clock_phases_keep_matching_capacitances():
    """The ``(J, K)`` component map survives selection of a batch member."""
    af = Frontend([[-2.0]], [[1.0, -1.0]], [[1.0]], dt=0.1)
    Cint = np.array([[[1.8e-12], [2.2e-12]], [[2.1e-12], [1.9e-12]]])
    rc = ActiveRC(
        af,
        Cint=Cint,
        Cp=0.2e-12,
        C_design=2e-12,
        gm=1e-3,
        Ro=1e6,
        Co=1e-12,
        omega_u=2.0,
    )
    assert (rc.J, rc.K) == (2, 2)
    for j in range(rc.J):
        for k in range(rc.K):
            _assert_resistor_kcl(rc, af, j, k)
    member = rc[1]
    np.testing.assert_array_equal(member.Cint[0], rc.Cint[1])
    np.testing.assert_array_equal(member.A[0], rc.A[1])


def test_active_rc_rejects_discrete_and_invalid_components():
    """Only a continuous ideal frontend and finite positive RC values apply."""
    dt = Frontend([[1.0]], [[0.0, -1.0]], [[1.0]], dt=1.0, discrete=True)
    with pytest.raises(ValueError, match="continuous-time"):
        ActiveRC(dt, 1e-12, 1e-3, 1e6, 1e-12)
    ct = Frontend([[-1.0]], [[1.0, -1.0]], [[1.0]], dt=0.1)
    with pytest.raises(ValueError, match="Co must be finite and positive"):
        ActiveRC(ct, 1e-12, 1e-3, 1e6, 0)
    with pytest.raises(ValueError, match="Cp must be finite and nonnegative"):
        ActiveRC(ct, 1e-12, 1e-3, 1e6, 1e-12, Cp=-1e-13)
    with pytest.raises(ValueError, match="Ro must be positive or infinite"):
        ActiveRC(ct, 1e-12, 1e-3, np.nan, 1e-12)


def test_active_rc_preserves_batch_and_phase_matrices():
    """Each ``(j, k)`` augmented row uses its own ideal ``A, B`` values."""
    A = np.array([[[[-1.0]], [[-2.0]]], [[[-3.0]], [[-4.0]]]])
    B = np.array([[[[1.0, -1.0]], [[2.0, -2.0]]], [[[3.0, -3.0]], [[4.0, -4.0]]]])
    af = Frontend(A, B, [[1.0]], dt=0.1)
    rc = ActiveRC(af, Cint=1e-12, gm=1e-3, Ro=1e6, Co=1e-12)
    assert (rc.J, rc.K, rc.N) == (2, 2, 2)
    np.testing.assert_allclose(rc.omega_u, [4.0])
    for j in range(rc.J):
        for k in range(rc.K):
            _assert_resistor_kcl(rc, af, j, k)
    np.testing.assert_array_equal(rc[1].A[0], rc.A[1])


def _assert_active_rc_equivalent(actual, expected):
    """Compare circuit dynamics, physical/derived components, and noise."""
    for name in (
        "A",
        "B",
        "C",
        "D",
        "C_hat",
        "D_hat",
        "Cint",
        "Cp",
        "C_design",
        "Ctot",
        "gm",
        "Ro",
        "Co",
        "omega_u",
        "DC_gain",
        "GBWP",
        "R_int",
        "R_A",
        "R_B",
        "G_A",
        "G_B",
        "capacitance_matrix",
        "opamp_voltage_noise",
        "opamp_current_noise",
        "state_covariance",
        "output_covariance",
    ):
        value, reference = getattr(actual, name), getattr(expected, name)
        if reference is None:
            assert value is None, name
        else:
            np.testing.assert_allclose(
                value, reference, rtol=1e-12, atol=0, err_msg=name
            )


@pytest.mark.parametrize("gm", [None, 2e-3])
@pytest.mark.parametrize("dc_gain", [1e3, np.inf])
@pytest.mark.parametrize(
    "noise",
    [
        {},
        {"thermal_noise": False},
        {
            "opamp_voltage_noise": [2e-9, 3e-9],
            "opamp_current_noise": 4e-12,
            "comparator_input_noise_rms": [1e-3, 2e-3],
            "temperature": 350.0,
        },
        {"thermal_noise": False, "v_n": [2e-9, 3e-9]},
    ],
)
def test_active_rc_specifications_match_physical_parameters(gm, dc_gain, noise):
    """Specs retain physical ABCD, parasitics, nominal sizing and noise modes."""
    af = Frontend(
        [[-2.0, 1.0], [0.5, -3.0]],
        [[1.0, -1.0, 0.0], [0.0, 0.0, -2.0]],
        np.eye(2),
        dt=0.1,
        C_hat=[[-1.0, 0.0]],
        D_hat=[[0.25, 0.5]],
    )
    af.state_covariance = np.diag([1e-6, 2e-6])
    af.output_covariance = np.diag([1e-6, 2e-6])
    common = dict(Cp=[0.2e-12, 0.3e-12], C_design=[2.5e-12, 3.5e-12], **noise)
    cint, gbwp = [2e-12, 3e-12], 300e6
    gm_reference = 1e-3 if gm is None else gm
    physical = ActiveRC(
        af,
        cint,
        gm_reference,
        dc_gain / gm_reference,
        gm_reference / (2 * np.pi * gbwp),
        **common,
    )
    specs = {} if gm is None else {"gm": gm}
    actual = ActiveRC(af, Cint=cint, DC_gain=dc_gain, GBWP=gbwp, **specs, **common)
    _assert_active_rc_equivalent(actual, physical)
    np.testing.assert_allclose(actual.gm, gm_reference)
    np.testing.assert_allclose(actual.DC_gain, dc_gain)
    np.testing.assert_allclose(actual.GBWP, gbwp)


@pytest.mark.parametrize("explicit_gm", [False, True])
def test_active_rc_specifications_broadcast_batches_states_and_cyclic_phases(
    explicit_gm,
):
    """Two gm/ideal phases and three GBWP phases combine into six phases."""
    scale = np.array([[[[1.0]], [[2.0]]], [[[3.0]], [[4.0]]]])
    af = Frontend(
        scale * np.array([[-2.0, 1.0], [0.5, -3.0]]),
        scale * np.array([[1.0, -1.0, 0.0], [0.0, 0.0, -2.0]]),
        np.eye(2),
        dt=0.1,
    )
    af.state_covariance = np.broadcast_to(np.diag([1e-6, 2e-6]), (2, 2, 2, 2))
    gm = (
        np.array([[[1e-3, 2e-3], [3e-3, 4e-3]]])
        if explicit_gm
        else np.full((1, 1, 2), 1e-3)
    )
    dc_gain = np.array([[1e3, 2e3], [3e3, 4e3]])
    gbwp = np.array([[[100e6, 200e6], [300e6, 400e6], [500e6, 600e6]]])
    common = dict(
        Cint=np.array([[2e-12, 3e-12], [2.2e-12, 2.8e-12]]),
        Cp=np.array([[[0.2e-12, 0.3e-12], [0.3e-12, 0.2e-12]]]),
        C_design=[2.2e-12, 3.3e-12],
        opamp_voltage_noise=[2e-9, 3e-9],
        opamp_current_noise=np.array([[1e-12, 2e-12], [3e-12, 4e-12]]),
    )
    # Expand independently of the component helpers used by ActiveRC.
    gm_full = np.broadcast_to(gm[:, np.arange(6) % gm.shape[1]], (2, 6, 2))
    gain_full = np.broadcast_to(dc_gain[:, None, :], (2, 6, 2))
    gbwp_full = np.broadcast_to(gbwp[:, np.arange(6) % 3], (2, 6, 2))
    physical = ActiveRC(
        af,
        gm=gm,
        Ro=gain_full / gm_full,
        Co=gm_full / (2 * np.pi * gbwp_full),
        **common,
    )
    specs = {"gm": gm} if explicit_gm else {}
    actual = ActiveRC(af, DC_gain=dc_gain, GBWP=gbwp, **specs, **common)
    assert (actual.J, actual.K, actual.N_ideal) == (2, 6, 2)
    _assert_active_rc_equivalent(actual, physical)
    np.testing.assert_allclose(actual.DC_gain, gain_full)
    np.testing.assert_allclose(actual.GBWP, gbwp_full)
    _assert_active_rc_equivalent(actual[1], physical[1])


@pytest.mark.parametrize("gm", [None, 2e-3])
@pytest.mark.parametrize(
    "specs", [{"DC_gain": 1e3, "Co": 1e-12}, {"Ro": 1e6, "GBWP": 300e6}]
)
def test_active_rc_allows_one_specification_with_other_physical_parameter(gm, specs):
    """Each specification can independently replace its physical parameter."""
    af = Frontend([[-2.0]], [[1.0, -1.0]], [[1.0]], dt=0.1)
    reference_gm = 1e-3 if gm is None else gm
    physical = ActiveRC(
        af,
        Cint=2e-12,
        gm=reference_gm,
        Ro=specs["DC_gain"] / reference_gm if "DC_gain" in specs else specs["Ro"],
        Co=reference_gm / (2 * np.pi * specs["GBWP"])
        if "GBWP" in specs
        else specs["Co"],
    )
    kwargs = {} if gm is None else {"gm": gm}
    actual = ActiveRC(af, Cint=2e-12, **specs, **kwargs)
    _assert_active_rc_equivalent(actual, physical)


@pytest.mark.parametrize("name", ["gm", "DC_gain", "GBWP"])
@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, -np.inf])
def test_active_rc_rejects_nonpositive_or_nan_specifications(name, value):
    """Invalid entries follow the physical component validation rules."""
    af = Frontend(-np.eye(2), [[1.0, -1.0], [1.0, -1.0]], [[1.0, 0.0]], dt=0.1)
    kwargs = dict(gm=1e-3, DC_gain=1e3, GBWP=300e6)
    kwargs[name] = [1.0, value]
    with pytest.raises(ValueError, match=f"{name} must be"):
        ActiveRC(af, Cint=2e-12, **kwargs)


@pytest.mark.parametrize("name", ["gm", "GBWP"])
def test_active_rc_requires_finite_transconductance_and_bandwidth(name):
    """Infinite DC gain is supported, but infinite gm or GBWP is not."""
    af = Frontend([[-2.0]], [[1.0, -1.0]], [[1.0]], dt=0.1)
    kwargs = dict(DC_gain=1e3, GBWP=300e6)
    kwargs[name] = np.inf
    with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
        ActiveRC(af, Cint=2e-12, **kwargs)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"Ro": 1e6, "Co": 1e-12}, "gm is required"),
        ({"gm": 1e-3, "GBWP": 300e6}, "supply Ro or DC_gain"),
        ({"DC_gain": 1e3}, "supply Co or GBWP"),
        ({"Ro": 1e6, "DC_gain": 1e3, "GBWP": 300e6}, "choose Ro or DC_gain"),
        ({"Co": 1e-12, "DC_gain": 1e3, "GBWP": 300e6}, "choose Co or GBWP"),
    ],
)
def test_active_rc_rejects_missing_or_conflicting_opamp_parameters(kwargs, message):
    """Each required physical parameter has exactly one source."""
    af = Frontend([[-2.0]], [[1.0, -1.0]], [[1.0]], dt=0.1)
    with pytest.raises(ValueError, match=message):
        ActiveRC(af, Cint=2e-12, **kwargs)


@pytest.mark.parametrize("name", ["DC_gain", "GBWP"])
@pytest.mark.parametrize(
    "value", [np.ones(3), np.ones((2, 3)), np.empty((0, 2)), np.empty((1, 0, 2))]
)
def test_active_rc_rejects_malformed_specification_arrays(name, value):
    """Specification shapes use the same component rules as Ro and Co."""
    af = Frontend(-np.eye(2), [[1.0, -1.0], [1.0, -1.0]], [[1.0, 0.0]], dt=0.1)
    kwargs = dict(DC_gain=1e3, GBWP=300e6)
    kwargs[name] = value
    with pytest.raises(ValueError, match=name):
        ActiveRC(af, Cint=2e-12, **kwargs)


def test_active_rc_rejects_incompatible_specification_batches():
    """Non-broadcastable specification batches keep the component error."""
    af = Frontend([[-2.0]], [[1.0, -1.0]], [[1.0]], dt=0.1)
    with pytest.raises(ValueError, match="incompatible J batch dimensions"):
        ActiveRC(af, Cint=2e-12, DC_gain=np.ones((2, 1)), GBWP=np.ones((3, 1)))


def test_gmc_thermal_noise_uses_fixed_gm_and_actual_capacitance():
    """Each (j, k) noise intensity follows its own Ctot and finite Ro."""
    af = Frontend([[-2.0]], [[1.0, -1.0]], [[1.0]], dt=0.01)
    af.state_covariance = [[0.25]]
    cint = np.array([[[2e-12], [3e-12]], [[4e-12], [5e-12]]])
    gmc = GmC(
        af,
        Cint=cint,
        C_design=2e-12,
        Ro=1e6,
        thermal_noise=True,
        temperature=300.0,
        gamma=1.5,
    )
    gm_sum = np.abs(gmc.gm_A).sum(-1) + np.abs(gmc.gm_B).sum(-1)
    expected = 0.25 + 2 * k_B * 300 * (1.5 * gm_sum + 1e-6) / cint**2
    np.testing.assert_allclose(gmc.state_covariance[..., 0, 0], expected[..., 0])
    np.testing.assert_array_equal(gmc[1].state_covariance[0], gmc.state_covariance[1])
    np.testing.assert_array_equal(
        GmC(af).state_covariance, GmC(af, thermal_noise=True).state_covariance
    )
    np.testing.assert_array_equal(
        GmC(af, thermal_noise=False).state_covariance, af.state_covariance
    )
    with pytest.raises(ValueError, match="thermal_noise or v_n"):
        GmC(af, thermal_noise=True, v_n=1e-9)


def test_active_rc_thermal_and_opamp_noise_follow_physical_nodes():
    """Resistor noise is shared by its terminals, then mapped through C."""
    af = Frontend([[-2.0]], [[1.0, -1.0]], [[1.0]], dt=0.01)
    rc = ActiveRC(
        af,
        Cint=np.array([[2e-12], [3e-12]]),
        C_design=2e-12,
        gm=1e-3,
        Ro=np.inf,
        Co=1e-12,
        omega_u=2.0,
        thermal_noise=True,
        opamp_voltage_noise=np.array([[2e-9], [3e-9]]),
        opamp_current_noise=4e-12,
    )
    for j in range(2):
        # A self-feedback resistor (4e-12 S) and two input resistors
        # (2e-12 S each), rather than one reference R_int.
        expected = 2 * k_B * 300 * np.array([[4e-12, -4e-12], [-4e-12, 8e-12]])
        expected[0, 0] += (1e-3 * (2e-9, 3e-9)[j]) ** 2 / 2
        expected[1, 1] += (4e-12) ** 2 / 2
        M = rc.capacitance_matrix[j, 0]
        np.testing.assert_allclose(
            M @ rc.state_covariance[j, 0] @ M.T, expected, rtol=1e-12, atol=1e-37
        )
    assert np.all(rc.state_covariance[..., 0, 1] != 0)
    np.testing.assert_array_equal(rc[1].state_covariance[0], rc.state_covariance[1])
    assert "Vna0_0p" in rc[0].netlist(2)
    assert "Vnb0_0p" in rc[0].netlist(2)
    assert "Vniin0" in rc[0].netlist(2)
    assert "Vnen0" in rc[0].netlist(2)
    assert "Bwn" not in rc[0].netlist(2)
    np.testing.assert_array_equal(
        ActiveRC(af, 2e-12, 1e-3, 1e6, 1e-12).state_covariance,
        ActiveRC(af, 2e-12, 1e-3, 1e6, 1e-12, thermal_noise=True).state_covariance,
    )
    assert (
        ActiveRC(af, 2e-12, 1e-3, 1e6, 1e-12, thermal_noise=False).state_covariance
        is None
    )
    with pytest.raises(ValueError, match="circuit noise parameters or v_n"):
        ActiveRC(af, 2e-12, 1e-3, 1e6, 1e-12, v_n=1e-9, thermal_noise=True)


@pytest.mark.parametrize("realization", ["gmc", "active_rc"])
def test_circuit_comparator_noise_is_input_referred_per_decision(realization):
    """Each comparator gets independent RMS noise added to inherited covariance."""
    af = Frontend([[-2.0]], [[1.0, -1.0, -1.0]], [[1.0], [1.0]], dt=0.01)
    af.output_covariance = np.array([[1e-6, 2e-7], [2e-7, 3e-6]])
    kwargs = {"comparator_input_noise_rms": [1e-3, 2e-3]}
    circuit = (
        GmC(af, **kwargs)
        if realization == "gmc"
        else ActiveRC(af, 2e-12, 1e-3, 1e6, 1e-12, **kwargs)
    )
    np.testing.assert_allclose(
        circuit.output_covariance, af.output_covariance + np.diag([1e-6, 4e-6])
    )
    np.testing.assert_array_equal(
        circuit[0].output_covariance, circuit.output_covariance
    )
    assert "Veta0" in circuit.netlist(2)
    with pytest.raises(ValueError, match="comparator_input_noise_rms"):
        if realization == "gmc":
            GmC(af, comparator_input_noise_rms=[-1, 0])
        else:
            ActiveRC(af, 2e-12, 1e-3, 1e6, 1e-12, comparator_input_noise_rms=[-1, 0])
