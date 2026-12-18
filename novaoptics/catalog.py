"""Real glass catalogs (Zemax AGF) and a PCA glass space.

AGF records used here::

    NM <name> <formula> <MIL> <nd> <vd> <exclude> <status> [<melt freq>]
    CD <c0> <c1> ... <c9>        dispersion coefficients (wavelength in um)
    LD <lambda_min> <lambda_max> validity range of the dispersion formula [um]
    IT <lambda> <tau> <thickness> internal transmittance tau [0..1] of a sample
                                  `thickness` [mm] thick at lambda [um]

Dispersion formulas: 1 = Schott (n^2 = a0 + a1 L^2 + a2 L^-2 + a3 L^-4 + a4 L^-6
+ a5 L^-8), 2 = Sellmeier 1 (n^2 - 1 = sum K_i L^2 / (L^2 - L_i)).  Status codes
follow Zemax: 0 standard, 1 preferred, 2 obsolete, 3 special, 4 melt.

PCA glass space
---------------
Each glass is the vector of its indices x_g = n_g(lambda_k) on a wavelength grid
covering the design band.  With mean mu and leading principal directions B,

    x(a) = mu + B a                (a: a few continuous glass coordinates)

The first coordinate is essentially the index level, the second the dispersion
and the third the partial dispersion (secondary spectrum), which an (n_d, V_d)
Cauchy model cannot represent at all.  A real glass g is exactly
x_g = mu + B a_g + r_g with a small residual r_g outside the span of B.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STATUS = {0: "standard", 1: "preferred", 2: "obsolete", 3: "special", 4: "melt"}


@dataclass
class Glass:
    name: str
    formula: int
    nd: float
    vd: float
    status: int
    coef: np.ndarray
    lmin: float = 0.0
    lmax: float = 100.0
    comment: str = ""  # AGF GC line
    # internal transmittance data (AGF IT lines): (wavelength [um], tau, thickness [mm])
    it: list = field(default_factory=list)

    def index(self, wl_um):
        L2 = np.asarray(wl_um, dtype=float) ** 2
        c = self.coef
        if self.formula == 2:  # Sellmeier 1
            n2 = 1.0 + c[0] * L2 / (L2 - c[1]) + c[2] * L2 / (L2 - c[3]) + c[4] * L2 / (L2 - c[5])
        elif self.formula == 1:  # Schott
            n2 = c[0] + c[1] * L2 + c[2] / L2 + c[3] / L2**2 + c[4] / L2**3 + c[5] / L2**4
        else:
            raise NotImplementedError(f"AGF dispersion formula {self.formula} ({self.name})")
        return np.sqrt(n2)


def read_agf(path) -> list[Glass]:
    """Parse a Zemax AGF file (CRLF or LF; UTF-8/Latin-1 tolerant)."""
    from .engine.zmx import read_text

    text = read_text(path)  # UTF-16 (as OpticStudio writes) / UTF-8 / Latin-1
    glasses, cur = [], None
    for line in text.splitlines():
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "NM":
            if cur is not None:
                glasses.append(cur)
            status = int(float(tok[7])) if len(tok) > 7 else 0
            cur = Glass(name=tok[1], formula=int(float(tok[2])), nd=float(tok[4]),
                        vd=float(tok[5]), status=status, coef=np.zeros(10))
        elif cur is not None and tok[0] == "CD":
            vals = [float(v) for v in tok[1:]]
            cur.coef[: len(vals)] = vals
        elif cur is not None and tok[0] == "GC":
            cur.comment = line[2:].strip()
        elif cur is not None and tok[0] == "LD":
            cur.lmin, cur.lmax = float(tok[1]), float(tok[2])
        elif cur is not None and tok[0] == "IT" and len(tok) >= 4:
            try:
                wl, tau, thick = (float(v) for v in tok[1:4])
            except ValueError:
                continue
            if wl > 0 and thick > 0:
                cur.it.append((wl, tau, thick))
    if cur is not None:
        glasses.append(cur)
    return glasses


@dataclass
class GlassSpace:
    """Catalog glasses sampled on a wavelength grid, with their PCA coordinates.

    Hashable by identity, so it can live in the (hashable) `Layout`.
    """

    names: list
    nd: np.ndarray
    vd: np.ndarray
    status: np.ndarray
    grid: np.ndarray  # wavelengths [um]
    X: np.ndarray  # [n_glass, n_grid] indices
    mu: np.ndarray
    B: np.ndarray  # [n_grid, k]
    coords: np.ndarray  # [n_glass, k] PCA coordinates of the catalog glasses
    resid: np.ndarray  # [n_glass, n_grid] part of each glass outside span(B)
    explained: np.ndarray  # variance fraction per component (all components)
    scale: np.ndarray = field(default=None)  # per-coordinate std over the catalog
    # Convex hull of the catalog in the (n_d/0.1, V_d/10) glass map: rows (a, b, c) with
    # a x + b y + c <= 0 inside (unit normals, so the value is a signed facet distance).
    # Bounds continuous (n_d, V_d) glasses to the region real glasses occupy.
    hull_ndvd: np.ndarray | None = None
    # "Normal glass" dispersion model: the normalized shape h(lambda) = (n - n_d)/(n_F - n_C)
    # regressed on (n_d, V_d) over the catalog (quadratic).  Continuous glasses use it
    # instead of a two-term Cauchy curve: 15x smaller index-curve error, with realistic
    # partial dispersion, and n_d, V_d reproduced exactly (h_F - h_C = 1 is preserved).
    h_coef: np.ndarray | None = None

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    @property
    def k(self):
        return self.B.shape[1]

    def grid_index(self, wl):
        """Position of a design wavelength on the grid (wavelengths must be on it)."""
        j = int(np.argmin(np.abs(self.grid - wl)))
        if abs(self.grid[j] - wl) > 1e-9:
            raise ValueError(f"wavelength {wl} um is not on the glass-space grid")
        return j

    def project(self, x):
        return (np.asarray(x) - self.mu) @ self.B

    def find(self, name):
        return self.names.index(name)


EXCLUDE_COMMENTS = ("augmented reality",)


def build_glass_space(glasses, wavelengths, k=3, n_grid=16, statuses=(1,),
                      exclude_comments=EXCLUDE_COMMENTS) -> GlassSpace:
    """PCA of catalog indices over the band spanned by `wavelengths` (plus those exact
    wavelengths, so the design wavelengths are evaluated without interpolation).

    `statuses`: AGF status codes to keep (default: preferred glasses only).
    `exclude_comments`: drop glasses whose AGF comment contains any of these strings;
    by default the AR waveguide wafers (e.g. SCHOTT RealView), which are thin
    substrates rather than bulk lens glass.  Pass () to keep them.
    """
    wl = np.asarray(wavelengths, dtype=float)
    lo, hi = wl.min(), wl.max()
    grid = np.unique(np.r_[np.linspace(lo, hi, n_grid), wl])
    cand = [g for g in glasses if g.status in statuses and g.lmin <= lo + 1e-9
            and g.lmax >= hi - 1e-9
            and not any(c.lower() in g.comment.lower() for c in exclude_comments)]
    # Drop optically identical entries (e.g. N-BK7 / N-BK7HT / N-BK7HTi: same glass,
    # different transmission grade), keeping the shortest name.
    cand.sort(key=lambda g: (len(g.name), g.name))
    keep, curves = [], []
    for g in cand:
        x = g.index(grid)
        if any(np.max(np.abs(x - y)) < 1e-7 for y in curves):
            continue
        keep.append(g)
        curves.append(x)
    X = np.array(curves)
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    B = Vt[:k].T
    coords = (X - mu) @ B
    resid = X - mu - coords @ B.T
    explained = S**2 / np.sum(S**2)
    from scipy.spatial import ConvexHull

    ndvd = np.c_[[g.nd / 0.1 for g in keep], [g.vd / 10.0 for g in keep]]
    hull_ndvd = ConvexHull(ndvd).equations
    from .glass import LAMBDA_C, LAMBDA_D, LAMBDA_F

    jF, jd, jC = (int(np.argmin(np.abs(grid - w))) for w in (LAMBDA_F, LAMBDA_D, LAMBDA_C))
    dFC = X[:, jF] - X[:, jC]
    H = (X - X[:, jd][:, None]) / dFC[:, None]
    h_coef, *_ = np.linalg.lstsq(normal_features(X[:, jd], (X[:, jd] - 1) / dFC), H, rcond=None)
    return GlassSpace(names=[g.name for g in keep], nd=np.array([g.nd for g in keep]),
                      vd=np.array([g.vd for g in keep]), status=np.array([g.status for g in keep]),
                      grid=grid, X=X, mu=mu, B=B, coords=coords, resid=resid,
                      explained=explained, scale=coords.std(0), hull_ndvd=hull_ndvd,
                      h_coef=h_coef)


def normal_features(nd, vd):
    """Regression features of the normal-glass model (numpy or jax arrays)."""
    v = vd / 50.0
    xp = np if isinstance(nd, np.ndarray) else __import__("jax.numpy", fromlist=["x"])
    return xp.stack([xp.ones_like(nd), nd, v, nd**2, nd * v, v**2], axis=-1)
