# ---
# jupyter:
#   jupytext:
#     formats: py:percent,md:myst
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.15.0
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Axisymmetric thermal simulation

# %% tags=["hide-input"]
from collections import OrderedDict

import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import LineString, box
from skfem import Basis, ElementTriP0
from skfem.io import from_meshio

from femwell.mesh import mesh_from_OrderedDict
from femwell.thermal import solve_thermal

# %% [markdown]
# Structures like ring resonators are rotationally symmetric about their axis.
# Passing `radius` to `solve_thermal` solves such a structure on its cross-section,
# with $x$ measured from the radius $R$ as in `compute_modes`, i.e. $r = R + x$.
# Heat flows are then per unit arc length at $x = 0$,
# so the total power of the ring is $2 \pi R$ times that.
#
# As a check we take a hollow cylinder with the inner wall at $r = a$ held at $T = 1$
# and the outer wall at $r = b$ held at $T = 0$.
# The analytic temperature is $T(r) = \ln(b / r) / \ln(b / a)$.

# %% tags=["remove-stderr"]
a, b, radius = 1, 3, 2

polygons = OrderedDict(
    inner=LineString([(a - radius, 0), (a - radius, 1)]),
    outer=LineString([(b - radius, 0), (b - radius, 1)]),
    cylinder=box(a - radius, 0, b - radius, 1),
)
mesh = from_meshio(mesh_from_OrderedDict(polygons, {}, default_resolution_max=0.05))

basis0 = Basis(mesh, ElementTriP0())
thermal_conductivity = basis0.zeros() + 1

# %% [markdown]
# We solve once with the radius and once without, which is the Cartesian case of a straight slab.

# %%
fixed_boundaries = {"inner": 1, "outer": 0}
basis, temperature = solve_thermal(
    basis0, thermal_conductivity, {}, {}, fixed_boundaries, radius=radius
)
_, temperature_cartesian = solve_thermal(basis0, thermal_conductivity, {}, {}, fixed_boundaries)

r = basis.doflocs[0] + radius
analytic = np.log(b / r) / np.log(b / a)
print(f"Maximum deviation from the analytic profile: {np.max(np.abs(temperature - analytic)):.1e}")

order = np.argsort(r)
plt.plot(r[order], analytic[order], "k", label="analytic")
plt.plot(r[order], temperature[order], ".", label="axisymmetric")
plt.plot(r[order], temperature_cartesian[order], ".", label="Cartesian")
plt.xlabel("$r/\\mathrm{\\mu m}$")
plt.ylabel("$T/\\mathrm{K}$")
plt.legend()
plt.show()
