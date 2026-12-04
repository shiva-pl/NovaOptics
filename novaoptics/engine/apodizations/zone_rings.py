"""Concentric opaque and transparent zones of equal width, an opaque central dot first.

The central dot has diameter WIDTH; around it the zones alternate, transparent first,
each WIDTH wide radially:

    opaque       r < WIDTH / 2
    transparent  WIDTH / 2  <= r < 3 WIDTH / 2
    opaque       3 WIDTH / 2 <= r < 5 WIDTH / 2
    ...

r is the radius in the entrance pupil [mm].  The pupil's own outline (its diameter) is
applied by the program, so the last zone is cut wherever the pupil ends.
"""

import jax.numpy as jnp

WIDTH = 1.0  # [mm] radial width of every zone, and the diameter of the central dot


def amplitude(x, y, pupil):
    r = jnp.hypot(x, y)
    zone = jnp.floor(r / WIDTH + 0.5)  # 0: the dot, 1: the first transparent ring, ...
    return jnp.where(jnp.mod(zone, 2.0) == 1.0, 1.0, 0.0)
