import numpy as np
from skfem import Basis, ElementTriP0, MeshTri

from femwell.thermal import solve_thermal


def rectangle(r_min, r_max, radius, n_r, subdomains=None):
    """Cross-section r_min < r < r_max, two square cells high, with x = r - radius."""
    x = np.linspace(r_min, r_max, n_r + 1) - radius
    mesh = MeshTri.init_tensor(x, x[:3] - x[0])
    mesh = mesh.with_boundaries(
        {
            "inner": lambda p: np.isclose(p[0], x[0]),
            "outer": lambda p: np.isclose(p[0], x[-1]),
        }
    )
    if subdomains:
        mesh = mesh.with_subdomains(subdomains)
    basis0 = Basis(mesh, ElementTriP0())
    return basis0, basis0.zeros() + 1


def test_hollow_cylinder():
    """Fixed inner and outer temperature give T(r) = ln(b / r) / ln(b / a)."""
    a, b, radius = 1, 3, 2
    basis0, k = rectangle(a, b, radius, n_r=100)
    basis, temperature = solve_thermal(basis0, k, {}, {}, {"inner": 1, "outer": 0}, radius=radius)

    r = basis.doflocs[0] + radius
    assert np.max(np.abs(temperature - np.log(b / r) / np.log(b / a))) < 1e-5


def test_large_radius_is_cartesian():
    radius = 1e7
    heater = {"heater": lambda p: (p[0] > 0.3) & (p[0] < 0.6)}
    basis0, k = rectangle(radius, radius + 1, radius, n_r=100, subdomains=heater)
    args = basis0, k, {"heater": 1}, {"heater": 1}, {"outer": 0}

    _, cartesian = solve_thermal(*args)
    _, axisymmetric = solve_thermal(*args, radius=radius)
    assert np.max(np.abs(axisymmetric - cartesian)) < 1e-6 * np.max(cartesian)


def test_heated_annulus():
    """Joule-heated annulus c < r < d in a solid cylinder held at T = 0 at r = b.

    The ring's total power sets the temperature outside the heater, so this checks
    that the solution is per unit arc length at x = 0 and the units of the example.
    """
    c, d, b, radius, n_r = 1.5, 2.5, 10, 1, 400  # um
    k_si = 1.5  # W/(m K)
    current_density, sigma = 1e-3, 1e5  # A/um^2, S/m
    heater = {"heater": lambda p: (p[0] > c - radius) & (p[0] < d - radius)}
    basis0, k = rectangle(0, b, radius, n_r=n_r, subdomains=heater)
    height = 2 * b / n_r
    basis, temperature = solve_thermal(
        basis0,
        k * k_si * 1e-12,
        {"heater": sigma},
        {"heater": current_density},
        {"outer": 0},
        radius=radius,
    )

    # analytic solution in SI units
    q = (current_density * 1e12) ** 2 / sigma  # W/m^3
    c, d, b, height = c * 1e-6, d * 1e-6, b * 1e-6, height * 1e-6
    power = q * np.pi * (d**2 - c**2) * height  # W, whole ring
    r = (basis.doflocs[0] + radius) * 1e-6
    r_heater = np.clip(r, c, d)
    expected = power / (2 * np.pi * k_si * height) * np.log(b / np.maximum(r, d))
    expected += (r < d) * q / (2 * k_si) * ((d**2 - r_heater**2) / 2 - c**2 * np.log(d / r_heater))

    assert np.max(np.abs(temperature - expected)) < 5e-5 * np.max(expected)
