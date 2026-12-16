"""Spot-pattern analysis: detect spots, fit a 2D lattice, search zone axes."""
import itertools
import numpy as np
from scipy import ndimage as nd


def detect_spots(gray, valid, thresh_pct=4.0):
    d = nd.gaussian_filter(gray, 1) - nd.gaussian_filter(gray, 8)
    inner = nd.binary_erosion(valid, iterations=4)
    peak = (d == nd.maximum_filter(d, 9)) & (d > thresh_pct / 100 * d[inner].max()) & inner
    pts = []
    for y, x in zip(*np.nonzero(peak)):
        y0, x0 = max(y - 3, 0), max(x - 3, 0)
        w = np.clip(d[y0:y + 4, x0:x + 4], 0, None)
        Y, X = np.indices(w.shape)
        pts.append((x0 + (w * X).sum() / w.sum(), y0 + (w * Y).sum() / w.sum()))
    # merge multiple maxima on one broad or streaked spot (brightest first)
    pts.sort(key=lambda p: -d[int(round(p[1])), int(round(p[0]))])
    sep = max(8, 0.018 * max(gray.shape))
    merged = []
    for p in pts:
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) > sep for q in merged):
            merged.append(p)
    return np.array(merged).reshape(-1, 2)


def fit_lattice(pts, centre, tol=0.15):
    """Fit from spot-to-spot vectors, so a poorly placed centre cannot spoil the basis.
    Returns (B [2x2, rows = basis px], centre, inlier mask)."""
    if len(pts) < 6:
        raise ValueError("Need at least 6 spots.")
    centre = np.asarray(centre, float)
    fits = []
    for k in np.argsort(np.linalg.norm(pts - centre, axis=1))[:8]:  # anchor spot
        v = pts - pts[k]
        r = np.linalg.norm(v, axis=1)
        near = [i for i in np.argsort(r) if r[i] > 8][:10]
        for i, j in itertools.combinations(near, 2):
            B = v[[i, j]]
            area = abs(np.linalg.det(B))
            if area < 0.3 * r[i] * r[j]:
                continue
            h = np.linalg.solve(B.T, v.T).T
            ok = np.abs(h - np.round(h)).max(1) < tol
            fits.append((ok.sum(), area, k, B, ok))
    if not fits:
        raise ValueError("Could not find two independent spot vectors.")
    most = max(f[0] for f in fits)
    _, _, k, B, ok = max((f for f in fits if f[0] >= 0.9 * most), key=lambda f: f[1])
    for _ in range(3):  # least-squares refinement
        h = np.round(np.linalg.solve(B.T, (pts - pts[k]).T).T)
        c = np.linalg.lstsq(np.c_[h[ok], np.ones(ok.sum())], pts[ok], rcond=None)[0]
        B, origin = c[:2], c[2]
        h = np.linalg.solve(B.T, (pts - origin).T).T
        ok = np.abs(h - np.round(h)).max(1) < tol
    origin = origin + np.round(np.linalg.solve(B.T, centre - origin)) @ B  # lattice point at beam
    return reduce_basis(B[0], B[1]), origin, ok


def reduce_basis(a, b):
    """Gauss reduction: two shortest vectors, angle <= 90 deg."""
    a, b = (a, b) if np.linalg.norm(a) <= np.linalg.norm(b) else (b, a)
    while True:
        b = b - np.round(a @ b / (a @ a)) * a
        if np.linalg.norm(b) >= np.linalg.norm(a) * (1 - 1e-9):
            break
        a, b = b, a
    return np.array([a, -b if a @ b < 0 else b])


def cell(B):
    a, b = np.linalg.norm(B, axis=1)
    ang = np.degrees(np.arccos(np.clip(B[0] @ B[1] / a / b, -1, 1)))
    return a, b, ang


def allowed_g(structure, gmax):
    """Reflections with non-zero structure factor (f ~ Z). g in 1/nm."""
    rec = structure.lattice.reciprocal_lattice_crystallographic.matrix * 10
    lim = [int(np.ceil(gmax * x / 10)) for x in structure.lattice.abc]
    hkl = np.array(list(itertools.product(*[range(-n, n + 1) for n in lim])))
    g = hkl @ rec
    n = np.linalg.norm(g, axis=1)
    keep = (n > 1e-6) & (n <= gmax)
    hkl, g = hkl[keep], g[keep]
    Z = np.array([sum(el.Z * occ for el, occ in s.species.items()) for s in structure])
    F = np.abs(np.exp(2j * np.pi * hkl @ structure.frac_coords.T) @ Z)
    ok = F > 0.02 * Z.sum()
    return hkl[ok], g[ok]


def match_zones(structure, meas, tol_len=5.0, tol_ang=3.0, umax=3):
    """Compare the measured cell with the shortest ALLOWED vectors of each zone."""
    m1, m2, mang = meas
    hkl, g = allowed_g(structure, max(3 * m2, 16))
    order = np.argsort(np.linalg.norm(g, axis=1))
    hkl, g = hkl[order], g[order]
    out, seen = [], set()
    for uvw in itertools.product(range(-umax, umax + 1), repeat=3):
        if uvw == (0, 0, 0) or np.gcd.reduce(uvw) != 1:
            continue
        idx = np.nonzero(hkl @ uvw == 0)[0]
        if len(idx) < 2:
            continue
        i = idx[0]
        cr = np.linalg.norm(np.cross(g[idx], g[i]), axis=1)
        nc = idx[cr > 1e-3 * np.linalg.norm(g[i]) * np.linalg.norm(g[idx], axis=1)]
        if not len(nc):
            continue
        a, b, ang = cell(reduce_basis(g[i], g[nc[0]]))
        if abs(ang - mang) > tol_ang or abs((b / a) / (m2 / m1) - 1) * 100 > tol_len:
            continue
        scale = float(np.sqrt(a * b / (m1 * m2)))  # true g / measured g
        key = (round(a, 3), round(b, 3), round(ang, 1))
        if key in seen:
            continue
        seen.add(key)
        out.append({"zone [uvw]": " ".join(map(str, uvw)),
                    "g1 hkl": " ".join(map(str, hkl[i])), "g2 hkl": " ".join(map(str, hkl[nc[0]])),
                    "d1 ref (nm)": round(1 / a, 4), "d2 ref (nm)": round(1 / b, 4),
                    "angle ref": round(ang, 1), "scale factor needed": round(scale, 3),
                    "fits calibration": abs(scale - 1) * 100 <= tol_len})
    return sorted(out, key=lambda r: abs(np.log(r["scale factor needed"])))


def library():
    from pymatgen.core import Lattice, Structure
    S = Structure.from_spacegroup
    spinel = lambda a, m1, m2: S("Fd-3m:1", Lattice.cubic(a), [m1, m2, "O"],
                                 [[0, 0, 0], [.625, .625, .625], [.38, .38, .38]])
    cor = lambda a, c, m: S("R-3c", Lattice.hexagonal(a, c), [m, "O"],
                            [[0, 0, .348], [.306, 0, .25]])
    return {"Ferrite (bcc Fe)": lambda: S("Im-3m", Lattice.cubic(2.876), ["Fe"], [[0, 0, 0]]),
            "FeCr2O4": lambda: spinel(8.378, "Fe", "Cr"), "Fe3O4": lambda: spinel(8.396, "Fe", "Fe"),
            "Cr2O3": lambda: cor(4.959, 13.594, "Cr"), "alpha-Fe2O3": lambda: cor(5.035, 13.747, "Fe")}
