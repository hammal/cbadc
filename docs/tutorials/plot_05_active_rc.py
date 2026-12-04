"""
An active-RC frontend
====================

Realize the same ideal frontend with resistors, capacitors and finite op-amps.
"""

import numpy as np

from cbadc.circuit import ActiveRC
from cbadc.frontend import Frontend, Sinusoid

ideal, _ = Frontend.leapfrog(N=3, OSR=32, BW=1e6)
ideal.input = Sinusoid(0.5, 1e5)

# %%
# Specify linear DC gain and gain-bandwidth in Hz. C_design sizes the
# resistors; actual feedback capacitance is Cint + Cp.
rc = ActiveRC(
    ideal, Cint=2e-12, Cp=0.2e-12, C_design=2.2e-12,
    DC_gain=1000, GBWP=300e6,
)
print("interstage resistances [ohm]:", rc.R_A[0, 0])
print("input and DAC resistances [ohm]:", rc.R_B[0, 0])

# %%
# Alternatively give physical gm, Ro and Co. At fixed gain and bandwidth,
# gm still determines output impedance and affects resistor loading.
gm = 1e-3
physical = ActiveRC(
    ideal, Cint=2e-12, Cp=0.2e-12, C_design=2.2e-12,
    gm=gm, Ro=1000 / gm, Co=gm / (2 * np.pi * 300e6),
    opamp_voltage_noise=5e-9,  # V/sqrt(Hz)
    opamp_current_noise=1e-12,  # A/sqrt(Hz)
)
result = physical.simulate(1024, record="x", seed=1, verbose=False)
print("state record:", result["x"].shape)
# Johnson noise is on by default; op-amp noise densities are separate inputs.
