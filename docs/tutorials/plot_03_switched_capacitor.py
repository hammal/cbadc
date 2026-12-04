"""
Switched-capacitor integrator
=============================

Realize a discrete-time frontend with two continuous-time switching phases.
The circuit includes finite op-amp gain and settling, switch thermal noise,
and optional input-referred op-amp and comparator noise.
"""

import matplotlib.pyplot as plt
import numpy as np

from cbadc import Frontend, Samples, SwitchedCapacitor

# %%
# Start with a discrete-time integrator and a held input. The first B column
# is the input contribution; the second is comparator feedback.
clock_period = 1e-6
samples = 0.4 * np.sin(2 * np.pi * np.arange(64) / 32)
ideal = Frontend(
    [[1]],
    [[0.25, -0.25]],
    [[1]],
    dt=clock_period,
    discrete=True,
    input=Samples(samples),
)

# %%
# C_design defaults to Cint. A coefficient of 0.25 therefore uses a 1 pF
# sampling capacitor for a 4 pF integration capacitor. gm, Ro and Co describe
# the op-amp; R_on is the resistance of each closed switch.
circuit = SwitchedCapacitor(
    ideal,
    Cint=4e-12,
    gm=1e-3,
    Ro=1e9,
    Co=1e-12,
    R_on=100,
    timing="delaying",  # or "non_delaying"
    temperature=300,  # K; switch thermal noise is on by default
    opamp_voltage_noise=5e-9,  # V/sqrt(Hz)
    opamp_current_noise=1e-12,  # A/sqrt(Hz)
    comparator_input_noise_rms=1e-3,  # V rms per decision
)
print(f"Input sampling capacitor: {circuit.Cs_B[0, 0, 0, 0] * 1e12:g} pF")

# %%
# Each simulator step is half a clock period. Keep every other sample to
# compare the integrator outputs and decisions at complete clock periods.
# thermal_noise=False disables switch noise; the supplied op-amp and
# comparator noise parameters remain active unless omitted.
count = len(samples)
reference = ideal.simulate(count, record=("x", "v"), engine="numpy", verbose=False)
result = circuit.simulate(
    2 * count, record=("x", "v"), engine="numpy", seed=7, verbose=False
)
time = np.arange(count) * clock_period * 1e6

fig, (ax, decisions) = plt.subplots(2, 1, sharex=True)
ax.plot(time, reference["x"][:, 0, 0], label="ideal")
ax.plot(time, result["x"][::2, 0, 0], label="switched capacitor", alpha=0.8)
ax.set(ylabel="Integrator output [V]")
ax.legend()
decisions.step(time, result["v"][::2, 0, 0], where="post")
decisions.set(xlabel="Time [µs]", ylabel="Decision")
fig.tight_layout()
