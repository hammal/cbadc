"""
Parametrizing a gm-C frontend
============================

Size transconductors from an ideal frontend, then vary the actual capacitors
without resizing the transconductors.
"""

import numpy as np

from cbadc.circuit import GmC
from cbadc.frontend import Frontend, Sinusoid

ideal, _ = Frontend.leapfrog(N=3, OSR=32, BW=1e6)
ideal.input = Sinusoid(0.5, 1e5)

# %%
# ``C_design`` sizes gm_A and gm_B. The actual capacitance is Cint + Cp;
# choose the nominal total for C_design to compensate nominal parasitics.
Cint, Cp = 2e-12, 0.2e-12
nominal = GmC(ideal, Cint=Cint, Cp=Cp, C_design=Cint + Cp, Ro=1e6)
print("transconductors [S]:", nominal.gm_A[0, 0])
print("total capacitances [F]:", nominal.Ctot[0, 0])

# %%
# Component values may be scalars, per-state arrays (N,), batches (J, N),
# or cyclic phases (J, K, N). Here two capacitor choices share the design.
capacitors = Cint * np.array([[1.0, 1.0, 1.0], [1.05, 0.95, 1.0]])
batch = GmC(ideal, Cint=capacitors, Cp=Cp, C_design=Cint + Cp, Ro=1e6)
result = batch.simulate(1024, record="x", seed=1, verbose=False)
print("batch states (time, state, batch):", result["x"].shape)

# %%
# Thermal noise is enabled by default; gamma and temperature set its level.
# Use thermal_noise=False to disable the added circuit thermal noise.
quiet = GmC(ideal, Cint=Cint, thermal_noise=False)
print("thermal noise enabled:", nominal.thermal_noise, quiet.thermal_noise)
