Validation against ngspice
==========================

:class:`~cbadc.circuit.GmC` and :class:`~cbadc.circuit.ActiveRC` generate
ngspice netlists from their realized components. The tests compare those
transients with cbadc using the same initial state and clock. These measured
gmC results below used ngspice 44; deterministic cases set
``thermal_noise=False``.

.. list-table::
   :header-rows: 1

   * - Example circuit
     - Same decisions
     - Maximum state error
   * - One-state gmC, finite ``Ro`` and ``Cp``
     - 64 / 64
     - 3.9e-7
   * - N=3 gmC leapfrog
     - 4096 / 4096
     - 3.9e-4

The N=3 leapfrog also gave 71.26 dB reconstructed SNR in **both** simulators.
Other leapfrog tests cover N=4 and N=7. A decision near ``y=0`` can eventually
split their feedback paths, so those tests compare states only up to the first
different decision and compare reconstructed SNR over the full record.

Noise runs use 4096 periods and discard the first 128. The state-noise case
uses ``state_covariance = [[4000]]``; the comparator case uses
``comparator_input_noise_rms = 0.25`` V. The independent random draws are
compared by state spread and decision switching rate, not sample by sample.

================= ============================ =============================
Noise source      State std (cbadc / ngspice)   Switching rate (cbadc / ngspice)
================= ============================ =============================
State             0.3228 / 0.3231              0.5105 / 0.5155
Comparator        0.3099 / 0.3102              0.5452 / 0.5563
================= ============================ =============================

These gmC runs check the simulator's noise mapping from the same covariance.
Separate thermal-noise tests inject OTA and output-resistor currents
independently, comparing variance with theory and ngspice, then checking
their sum, temperature/capacitance scaling, clock-step changes, and closed-loop
PSD and SNDR across seeds.

Active-RC resistor topology and noise
------------------------------------------

Active-RC uses explicit resistor connections for every nonzero ideal ``A``
and ``B`` coefficient, including input, DAC, self-feedback and interstage
paths. A feedback capacitor connects each op-amp output to its inverting
summing node. ``Co`` and ``Ro`` terminate the output; the op-amp itself is a
noiseless transconductance plus optional characterized input noise. Both
ends of an interstage resistor participate in the nodal equations, including
loading of the driving output. Finite-gain dynamics therefore differ from
the former cascade of ideal integrator and op-amp pole.
Intrinsic ``gm*Ro`` gain and ``gm/(2*pi*Co)`` bandwidth alone do not guarantee
negligible error under those loads: ``gm`` also determines output drive.
High-resolution ideal-limit tests therefore use negligible loading error,
and a separate regression retains the loss with a weaker output stage.
To test inverse-capacitance thermal-noise scaling at fixed dynamics, scale
``Cint``, ``Cp``, ``C_design``, ``Co`` and ``gm`` together and scale ``Ro``
inversely. Changing only integration capacitance changes resistor loading
relative to the op-amp and does not preserve the deterministic model.

The first ``N`` states remain output voltages. The added ``N`` states now
represent summing-node voltages, replacing the former internal pole states.
Custom initial states and limits on those added states must use this new
meaning. ``Cp`` retains its additive capacitance convention and is explicitly
placed parallel to the feedback capacitor. ``R_int`` remains a reference
attribute; inspect ``R_A`` and ``R_B`` for actual branch resistances.

Signed coefficients use differential pairs with straight or crossed resistor
connections. All public component values are differential-equivalent values.
In the netlist each half has ``2*Cint``, ``2*Cp``, ``2*Co``, ``Ro/2`` and
branch resistances ``R_A/2`` or ``R_B/2``. Each half's amplifier current is
``gm`` times the full differential input voltage. A noiseless common-mode
servo stabilizes common mode without contributing differential current.
Unloaded behavioral voltage readouts expose the differential states to the
shared comparator, initial-state and recording machinery; they do not carry
interstage signals.

Every external resistor has its own independent transient noise current,
with one-sided PSD ``4*k_B*T/R``. That one current flows through both
terminals. The two half-circuit currents recover the public equivalent
resistor's PSD, and the capacitance matrix maps nodal currents into correlated
state derivatives. ``Ro`` represents active output impedance: its internal
noise is characterized through the op-amp noise parameters, rather than
counted again as a passive external resistor. Inherited frontend state noise
is added separately, once.

Previously, the ngspice model reproduced the same state equations using ideal
controlled current sources for these connections and injected the same
assumed covariance. Its separate ActiveRC noise reference also assumed just
one ``R_int`` per stage. Those comparisons could validate propagation but
could not detect missing resistor branches. The replacement tests include:

* Single-stage and coupled-stage clocked transients, both connection signs,
  finite/infinite ``Ro``, and full-width, delayed and return-to-zero DACs.
* A separately hand-written two-op-amp resistor circuit, with explicit
  source loading, compared against cbadc and the generated netlist.
* Native ngspice ``.noise`` spectra and integrated noise from that reference
  circuit, at two temperatures and both outputs, without cbadc noise sources.
* Transient branch-noise variance, independent op-amp voltage/current noise,
  and closed-loop PSD/SNDR comparisons across seeds.

``.noise`` is a small-signal frequency-domain check of the analog network.
The clocked, quantized loop is validated with noisy ``.tran`` simulations.

Supported netlists have ``J = K = 1``, binary
comparators, and constant DAC pulses; batch tests select members separately.

Run ``make test-ngspice-docker`` with Docker, ``make test-ngspice-podman`` with
Podman, or ``make test-ngspice`` with a local ngspice that includes XSPICE.
