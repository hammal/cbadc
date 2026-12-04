"""
Clock jitter
============

Simulate a repeating pattern of clock-edge errors and inspect the actual
sampling times.
"""

import matplotlib.pyplot as plt
import numpy as np

from cbadc.frontend import Frontend, Sinusoid

# %%
# ``edge_errors`` gives the displacement in seconds from each ideal edge.
# The first edge has zero error; subsequent edges cycle through the array.
# Here the pattern is deliberately large so it is easy to see.
af, _ = Frontend.leapfrog(N=3, OSR=32, BW=1e6)
af.input = Sinusoid(0.5, 1e5)
errors = af.dt * np.array([0.05, -0.05, 0.02, -0.02])
result = af.simulate(128, edge_errors=errors, record=("t", "u", "v"),
                     engine="numpy", verbose=False)

# %%
# ``t`` contains the actual edge times. The source continues evolving at
# those times, and the DAC pulse and frontend are discretized over each
# resulting interval. All batch members share this clock.
i = np.arange(result["t"].size)
fig, ax = plt.subplots(figsize=(7, 2.5), constrained_layout=True)
ax.step(i[:20], (result["t"][:20] - i[:20] * af.dt) / af.dt,
        where="mid")
ax.set(xlabel="Clock edge", ylabel="Edge error / period")
ax.grid(alpha=0.3)
plt.show()

# %%
# A randomly generated array may be supplied, but it repeats during the run;
# this is periodic edge jitter, not fresh random jitter at every edge. Pulse
# windows scale with the period in which they start. Long-pulse startup uses
# repeating timing history and can leave a persistent state offset. Edge jitter
# currently requires a continuous-time frontend and does not support flicker
# noise.
