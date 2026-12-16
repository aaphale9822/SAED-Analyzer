"""SAED ring pattern analyser (MVP).  Run:  streamlit run app.py"""
import io
import itertools
import json

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import sparse
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, savgol_filter
from scipy.sparse.linalg import spsolve

import spot_mode as sm

# ----------------------------------------------------------------------------
# Core functions
# ----------------------------------------------------------------------------


def to_gray(img):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img.astype(np.float64)


def build_mask(shape, cx, cy, rmin=0, rmax=None, rects=None, poly=None, sector=None):
    """Return boolean array: True = valid pixel used in analysis."""
    h, w = shape
    valid = np.ones((h, w), bool)
    yy, xx = np.indices((h, w))
    dx, dy = xx - cx, yy - cy
    r = np.hypot(dx, dy)
    if rmin > 0:
        valid &= r >= rmin
    if rmax:
        valid &= r <= rmax
    for (x0, y0, x1, y1) in rects or []:
        valid[int(min(y0, y1)):int(max(y0, y1)) + 1, int(min(x0, x1)):int(max(x0, x1)) + 1] = False
    if poly is not None and len(poly) >= 3:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
        valid &= m == 0
    if sector is not None:
        a0, a1 = sector[0] % 360, sector[1] % 360
        th = np.degrees(np.arctan2(dy, dx)) % 360
        inside = (th >= a0) & (th <= a1) if a0 <= a1 else (th >= a0) | (th <= a1)
        valid &= ~inside
    return valid


def radial_profile(img, cx, cy, valid, oversample=2):
    """Azimuthal average. Returns radius (px) and mean intensity per bin."""
    yy, xx = np.indices(img.shape)
    r = np.hypot(xx - cx, yy - cy)
    idx = (r * oversample).astype(int)
    w = valid.astype(float)
    sums = np.bincount(idx.ravel(), (img * w).ravel())
    cnts = np.bincount(idx.ravel(), w.ravel())
    ok = cnts > 5
    x = (np.arange(len(sums)) + 0.5) / oversample
    prof = np.zeros_like(sums)
    prof[ok] = sums[ok] / cnts[ok]
    return x[ok], prof[ok]


def als_baseline(y, lam=1e6, p=0.01, niter=10):
    """Asymmetric least squares baseline (Eilers & Boelens)."""
    n = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(n, n - 2))
    DDT = lam * D.dot(D.T)
    w = np.ones(n)
    z = y
    for _ in range(niter):
        W = sparse.spdiags(w, 0, n, n)
        z = spsolve((W + DDT).tocsc(), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def gauss(x, a, mu, s, c):
    return a * np.exp(-((x - mu) ** 2) / (2 * s ** 2)) + c


def detect_peaks(x, y, prom_frac=0.03, min_dist_px=4, smooth=11, lam=1e6):
    """Background-subtract, find peaks, fit Gaussians. Returns list of dicts, baseline, corrected."""
    base = als_baseline(y, lam=lam)
    corr = y - base
    win = smooth if smooth % 2 == 1 else smooth + 1
    sm = savgol_filter(corr, min(win, len(corr) - 1 - (len(corr) % 2 == 0)), 3)
    dx = np.median(np.diff(x))
    pk, _ = find_peaks(sm, prominence=prom_frac * sm.max(), distance=max(1, int(min_dist_px / dx)))
    out = []
    edge = 6.0
    pk = [i for i in pk if x[0] + edge < x[i] < x[-1] - edge]
    for i in pk:
        half = int(max(6, 8 / dx))
        lo, hi = max(0, i - half), min(len(x), i + half + 1)
        try:
            p0 = [sm[i], x[i], 2.0, 0]
            popt, _ = curve_fit(gauss, x[lo:hi], corr[lo:hi], p0=p0, maxfev=4000)
            if abs(popt[1] - x[i]) > 5 or popt[0] <= 0:
                raise RuntimeError
            mu, s, a = popt[1], abs(popt[2]), popt[0]
        except Exception:
            mu, s, a = x[i], 2.0, sm[i]
        out.append(dict(R_px=mu, fwhm_px=2.3548 * s, height=a))
    return out, base, corr


def spotty_index(img, cx, cy, valid, R, width, nsec=36):
    yy, xx = np.indices(img.shape)
    r = np.hypot(xx - cx, yy - cy)
    th = (np.degrees(np.arctan2(yy - cy, xx - cx)) % 360)
    ann = valid & (np.abs(r - R) <= max(width, 2))
    vals = []
    for k in range(nsec):
        m = ann & (th >= k * 360 / nsec) & (th < (k + 1) * 360 / nsec)
        if m.sum() > 10:
            vals.append(img[m].mean())
    if len(vals) < 4 or np.mean(vals) == 0:
        return np.nan
    return float(np.std(vals) / np.mean(vals))


def autocentre(img, cx0, cy0, valid, search=12, rmin=20):
    """Pick centre maximising the sharpness (variance) of the radial profile."""
    best, bc = -1, (cx0, cy0)
    for dy in range(-search, search + 1, 2):
        for dx in range(-search, search + 1, 2):
            x, p = radial_profile(img, cx0 + dx, cy0 + dy, valid, oversample=1)
            m = x > rmin
            if m.sum() < 10:
                continue
            q = p[m]
            sc = np.var(np.diff(q))
            if sc > best:
                best, bc = sc, (cx0 + dx, cy0 + dy)
    # refine to 1 px
    cx1, cy1 = bc
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            x, p = radial_profile(img, cx1 + dx, cy1 + dy, valid, oversample=1)
            m = x > rmin
            sc = np.var(np.diff(p[m]))
            if sc > best:
                best, bc = sc, (cx1 + dx, cy1 + dy)
    return bc


# ---- structures ------------------------------------------------------------

def _allowed(kind, h, k, l):
    hkl = (h, k, l)
    s = h + k + l
    unmixed = len({x % 2 for x in hkl}) == 1
    even = all(x % 2 == 0 for x in hkl)
    if kind == "sc":
        return True
    if kind == "bcc":
        return s % 2 == 0
    if kind == "fcc":
        return unmixed
    if kind == "diamond":
        return unmixed and (not even or s % 4 == 0)
    if kind == "spinel":  # approximate Fd-3m (Fe3O4)
        return unmixed and (not even or s % 4 == 0 or h == k == l)
    return False


def cubic_reflections(kind, a_ang, hmax=8):
    """List of (N, hkl-label, d_nm) for a cubic phase, merged by N."""
    seen = {}
    for h, k, l in itertools.product(range(0, hmax + 1), repeat=3):
        N = h * h + k * k + l * l
        if N == 0 or not (h >= k >= l) or not _allowed(kind, h, k, l):
            continue
        seen.setdefault(N, f"{h}{k}{l}")
    return [(N, lab, a_ang / 10.0 / np.sqrt(N)) for N, lab in sorted(seen.items())]


CUBIC_LIB = {  # name: (kind, a in Angstrom)
    "Au (fcc)": ("fcc", 4.078), "Ag (fcc)": ("fcc", 4.086), "Cu (fcc)": ("fcc", 3.615),
    "Pt (fcc)": ("fcc", 3.924), "Al (fcc)": ("fcc", 4.050), "Ni (fcc)": ("fcc", 3.524),
    "Pd (fcc)": ("fcc", 3.890), "NaCl": ("fcc", 5.640), "Fe (bcc)": ("bcc", 2.866),
    "W (bcc)": ("bcc", 3.165), "Si (diamond)": ("diamond", 5.431),
    "Ge (diamond)": ("diamond", 5.658), "Fe3O4 (spinel)": ("spinel", 8.396),
    "CdSe (zinc blende)": ("fcc", 6.077), "ZnS (zinc blende)": ("fcc", 5.410),
}


def pmg_library():
    """Non-cubic phases built with pymatgen (optional dependency)."""
    from pymatgen.core import Lattice, Structure
    S = Structure.from_spacegroup
    return {
        "ZnO (wurtzite)": lambda: S("P6_3mc", Lattice.hexagonal(3.250, 5.207), ["Zn", "O"],
                                    [[1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0.382]]),
        "CdS (wurtzite)": lambda: S("P6_3mc", Lattice.hexagonal(4.136, 6.713), ["Cd", "S"],
                                    [[1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0.375]]),
        "TiO2 anatase": lambda: S("I4_1/amd", Lattice.tetragonal(3.785, 9.514), ["Ti", "O"],
                                  [[0, 0, 0], [0, 0, 0.2081]]),
        "TiO2 rutile": lambda: S("P4_2/mnm", Lattice.tetragonal(4.594, 2.959), ["Ti", "O"],
                                 [[0, 0, 0], [0.3053, 0.3053, 0]]),
        "Graphite": lambda: S("P6_3/mmc", Lattice.hexagonal(2.464, 6.711), ["C", "C"],
                              [[0, 0, 0.25], [1 / 3, 2 / 3, 0.25]]),
    }


def pmg_reflections(structure, dmin_nm=0.07):
    """Reflections (relative intensity, hkl label, d_nm) from a pymatgen Structure."""
    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    pat = XRDCalculator(wavelength=0.5).get_pattern(structure, scaled=True, two_theta_range=(0, 120))
    rows = []
    for I, hk, d in zip(pat.y, pat.hkls, pat.d_hkls):
        if d / 10 < dmin_nm:
            continue
        lab = ",".join("".join(str(i) for i in h["hkl"]) for h in hk[:2])
        rows.append((float(I), lab, d / 10.0))
    return rows


def ring_ratio_analysis(R):
    """Compare (R_n/R_1)^2 to SC/BCC/FCC/diamond. Tries skipping 1 leading ring
    (in case a spurious/overlapping first ring was detected). Ranked by mean error."""
    R_all = np.asarray(R, float)
    res = []
    for kind in ("sc", "bcc", "fcc", "diamond"):
        Ns = sorted({h * h + k * k + l * l for h, k, l in itertools.product(range(0, 10), repeat=3)
                     if (h, k, l) != (0, 0, 0) and _allowed(kind, h, k, l)})
        Ns = np.array(Ns[:25], float)
        best = (np.inf, None, None, 0)
        for skip in range(0, max(1, min(2, len(R_all) - 2))):
            R = R_all[skip:]
            for s in range(min(3, len(Ns))):
                pred = (R / R[0]) ** 2 * Ns[s]
                near = Ns[np.abs(pred[:, None] - Ns[None, :]).argmin(axis=1)]
                err = float(np.mean(np.abs(pred - near) / near) * 100)
                err += 3.0 * (len(near) - len(set(near.tolist())))  # penalise two rings -> same N
                err += 0.5 * skip
                # penalise allowed reflections that should be visible but were not assigned
                missing = [n for n in Ns if n <= max(near) and n not in set(near.tolist())]
                err += 1.0 * len(missing)
                if err < best[0]:
                    best = (err, int(Ns[s]), near.astype(int).tolist(), skip)
        res.append(dict(Structure=kind.upper(), Mean_error_pct=round(best[0], 2),
                        First_ring_N=best[1], Rings_skipped=best[3], N_assigned=str(best[2])))
    return pd.DataFrame(res).sort_values("Mean_error_pct").reset_index(drop=True)


def match_rings(d_meas_nm, refs, tol_pct=3.0):
    """Assign each measured d to the nearest reference d within tol. refs: list of (info, label, d_nm)."""
    rows = []
    for i, dm in enumerate(d_meas_nm, 1):
        best = min(refs, key=lambda r: abs(r[2] - dm))
        err = (dm - best[2]) / best[2] * 100
        ok = abs(err) <= tol_pct
        rows.append({"Ring": i, "d_meas (nm)": round(dm, 4),
                     "hkl": best[1] if ok else "-",
                     "d_ref (nm)": round(best[2], 4) if ok else np.nan,
                     "Error %": round(err, 2) if ok else np.nan,
                     "info": best[0] if ok else np.nan})
    return pd.DataFrame(rows)


def draw_overlay(rgb, cx, cy, rings_px, labels, valid=None, crosshair=True):
    out = rgb.copy()
    if valid is not None:
        red = out.copy()
        red[~valid] = (255, 0, 0)
        out = cv2.addWeighted(red, 0.35, out, 0.65, 0)
    ov = out.copy()
    for R, lab in zip(rings_px, labels):
        cv2.circle(ov, (int(round(cx)), int(round(cy))), int(round(R)), (0, 255, 120), 1, cv2.LINE_AA)
    out = cv2.addWeighted(ov, 0.7, out, 0.3, 0)
    for R, lab in zip(rings_px, labels):
        cv2.putText(out, lab, (int(cx - 12), int(cy - R) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 0), 1, cv2.LINE_AA)
    if crosshair:
        cv2.drawMarker(out, (int(round(cx)), int(round(cy))), (255, 60, 60), cv2.MARKER_CROSS, 20, 1)
    return out


def parse_rects(text):
    rects = []
    for line in text.strip().splitlines():
        try:
            v = [float(t) for t in line.replace(";", ",").split(",") if t.strip()]
            if len(v) == 4:
                rects.append(tuple(v))
        except ValueError:
            pass
    return rects


def parse_poly(text):
    try:
        pts = [tuple(float(t) for t in p.split(",")) for p in text.strip().split(";") if p.strip()]
        return pts if len(pts) >= 3 else None
    except ValueError:
        return None


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="SAED Analyser", layout="centered")
    st.title("SAED ring pattern analyser")
    st.caption("Upload → Calibrate → Centre → Mask → Profile → Identify → Export")

    up = st.file_uploader("Upload SAED image (JPG/PNG/TIFF)", type=["jpg", "jpeg", "png", "tif", "tiff"])
    cam = st.camera_input("...or take a photo", label_visibility="collapsed") if st.toggle("Use camera") else None
    src = up or cam
    if src is None:
        st.info("Upload an image to begin.")
        return
    arr = cv2.imdecode(np.frombuffer(src.getvalue(), np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        st.error("Could not read this image.")
        return
    if arr.dtype != np.uint8:  # 16/32-bit TIFF: rescale for processing
        a = np.nan_to_num(arr.astype(np.float64))
        lo, hi = np.percentile(a, (0.1, 99.9))
        arr = (np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1) * 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    else:
        arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2RGB)
    if max(arr.shape[:2]) > 2048:  # limit memory use on hosted servers
        f = 2048 / max(arr.shape[:2])
        arr = cv2.resize(arr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        st.info(f"Large image resized by {f:.3f}. Scale bar length must be in resized pixels "
                f"(original pixels x {f:.3f}).")
    H0, W0 = arr.shape[:2]

    t_img, t_cal, t_cen, t_mask, t_prof, t_id, t_exp, t_spot = st.tabs(
        ["Image", "Calibrate", "Centre", "Mask", "Profile", "Identify", "Export", "Spots"])

    # ---- Image / crop
    with t_img:
        st.write(f"Image size: {W0} × {H0} px. Crop to a single pattern (e.g. panel b only).")
        c1, c2 = st.columns(2)
        x0 = c1.number_input("Crop x0", 0, W0 - 2, 0, 10)
        x1 = c2.number_input("Crop x1", 1, W0, W0, 10)
        y0 = c1.number_input("Crop y0", 0, H0 - 2, 0, 10)
        y1 = c2.number_input("Crop y1", 1, H0, H0, 10)
        gamma = st.slider("Display gamma", 0.3, 2.0, 0.6, 0.05)
        if x1 <= x0 or y1 <= y0:
            st.error("Crop box is empty.")
            return
    crop = arr[int(y0):int(y1), int(x0):int(x1)]
    gray = to_gray(crop)
    h, w = gray.shape
    disp8 = (255 * (gray / max(gray.max(), 1)) ** gamma).clip(0, 255).astype(np.uint8)
    disp_rgb = cv2.cvtColor(disp8, cv2.COLOR_GRAY2RGB)
    with t_img:
        st.image(disp_rgb, caption="Cropped pattern", width='stretch')

    # ---- Calibration
    with t_cal:
        st.write("Measure the scale bar length in pixels (use the crop/original image) and enter its value.")
        bar_px = st.number_input("Scale bar length (px)", 1.0, 5000.0, 105.0, 1.0)
        bar_val = st.number_input("Scale bar value", 0.001, 1000.0, 5.0, 0.5)
        bar_unit = st.radio("Unit", ["1/nm", "1/Å"], horizontal=True)
        conv = st.radio("d-spacing convention", ["d = 1/R", "d = 2π/R"], horizontal=True)
        px_per_nm1 = bar_px / (bar_val if bar_unit == "1/nm" else bar_val * 10)
        st.success(f"1 nm⁻¹ = {px_per_nm1:.2f} px")
        k_conv = 1.0 if conv == "d = 1/R" else 2 * np.pi

    # ---- Centre
    with t_cen:
        st.write("Set the direct-beam position (in cropped-image pixels).")
        cx = st.number_input("Centre x", 0.0, float(w), float(st.session_state.get("cx", w / 2)), 1.0, key="cx_in")
        cy = st.number_input("Centre y", 0.0, float(h), float(st.session_state.get("cy", h / 2)), 1.0, key="cy_in")
        st.session_state["cx"], st.session_state["cy"] = cx, cy
        c1, c2, c3, c4 = st.columns(4)
        if c1.button("←"): st.session_state["cx"] = cx - 1; st.rerun()
        if c2.button("→"): st.session_state["cx"] = cx + 1; st.rerun()
        if c3.button("↑"): st.session_state["cy"] = cy - 1; st.rerun()
        if c4.button("↓"): st.session_state["cy"] = cy + 1; st.rerun()
        search = st.slider("Auto-centre search range (px)", 4, 40, 12)
        st.caption("Auto-centre uses the masks set in the Mask tab. Set the mask first for best results.")
        auto_btn = st.button("Auto-centre around current position")

    # ---- Mask
    with t_mask:
        rmin = st.number_input("Mask inner radius (px) — bright central spot", 0, 500, 15)
        rmax = st.number_input("Max radius (px, 0 = none)", 0, 5000, 0)
        rects_txt = st.text_area("Rectangles to exclude: x0,y0,x1,y1 per line (cropped-image px)",
                                 "", height=70, help="Use for scale bar text, icons, labels.")
        poly_txt = st.text_input("Polygon to exclude: x,y;x,y;x,y...", "",
                                 help="Use for the beam stop shadow.")
        use_sec = st.checkbox("Exclude an angular sector (beam stop pointing from the centre)")
        sec = None
        if use_sec:
            a0 = st.slider("Sector start (deg, 0 = right, clockwise)", -180, 360, -25)
            a1 = st.slider("Sector end (deg)", -180, 360, 25)
            sec = (a0, a1)

    rects, poly = parse_rects(rects_txt), parse_poly(poly_txt)
    valid = build_mask((h, w), cx, cy, rmin, rmax or None, rects, poly, sec)

    if auto_btn:
        ncx, ncy = autocentre(gray, cx, cy, valid, search=search, rmin=max(rmin, 20))
        st.session_state["cx"], st.session_state["cy"] = float(ncx), float(ncy)
        st.rerun()

    with t_cen:
        st.image(draw_overlay(disp_rgb, cx, cy, [], [], None), caption="Centre (red cross)", width='stretch')
    with t_mask:
        st.image(draw_overlay(disp_rgb, cx, cy, [], [], valid), caption="Red = excluded from analysis",
                 width='stretch')

    # ---- Profile
    with t_prof:
        prom = st.slider("Peak prominence (% of max)", 0.5, 30.0, 3.0, 0.5) / 100
        lam = 10 ** st.slider("Background stiffness (log10 λ)", 3.0, 9.0, 6.0, 0.5)
        mind = st.slider("Min ring separation (px)", 2, 30, 5)
        x, y = radial_profile(gray, cx, cy, valid)
        x = x[x >= max(rmin, 1)]
        y = y[-len(x):]
        peaks, base, corr = detect_peaks(x, y, prom, mind, 11, lam)

        rows = []
        for i, p in enumerate(peaks, 1):
            R_nm = p["R_px"] / px_per_nm1
            d_nm = k_conv / R_nm
            rows.append({"Ring": i, "R (px)": round(p["R_px"], 2), "R (1/nm)": round(R_nm, 3),
                         "d (nm)": round(d_nm, 4), "d (Å)": round(d_nm * 10, 3),
                         "Rel. intensity": round(p["height"] / max(q["height"] for q in peaks), 3),
                         "FWHM (px)": round(p["fwhm_px"], 2),
                         "Spotty index": round(spotty_index(gray, cx, cy, valid, p["R_px"], p["fwhm_px"]), 2)})
        df = pd.DataFrame(rows)

        fig = go.Figure()
        fig.add_scatter(x=x, y=y, name="Profile", line=dict(width=1))
        fig.add_scatter(x=x, y=base, name="Background", line=dict(dash="dot"))
        fig.add_scatter(x=x, y=corr, name="Corrected", line=dict(width=1))
        if len(df):
            fig.add_scatter(x=df["R (px)"], y=np.interp(df["R (px)"], x, corr), mode="markers+text",
                            text=df["Ring"].astype(str), textposition="top center", name="Rings",
                            marker=dict(size=8, color="red"))
        fig.update_layout(xaxis_title="Radius (px)", yaxis_title="Intensity", height=380,
                          margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
        st.plotly_chart(fig, width='stretch')
        if len(df) == 0:
            st.warning("No rings found. Lower the prominence or check the centre and masks.")
        else:
            st.dataframe(df, width='stretch', hide_index=True)
            st.caption("Spotty index = variation of intensity around the ring (higher = spottier, ~0.1-0.2 = smooth).")
            st.download_button("Download CSV", df.to_csv(index=False), "saed_rings.csv", "text/csv")

    # ---- Identify
    with t_id:
        if len(df) < 2:
            st.info("Need at least 2 detected rings.")
            ref_tbl = None
        else:
            st.subheader("Ring-ratio analysis")
            rr = ring_ratio_analysis(df["R (px)"].values)
            st.dataframe(rr, width='stretch', hide_index=True)
            st.caption("Lowest error = best-fitting cubic lattice type (HCP and lower symmetry need a CIF/library match). "
                       "Ring patterns are ambiguous; treat this as a guide.")

            st.subheader("Phase matching")
            tol = st.slider("Tolerance (%)", 0.5, 8.0, 3.0, 0.5)
            names = list(CUBIC_LIB)
            try:
                pm = pmg_library()
                names += list(pm)
            except Exception:
                pm = {}
            chosen = st.multiselect("Library phases", names, default=[n for n in names if n.startswith("Au")][:1])
            cif = st.file_uploader("...or upload CIF", type=["cif"])
            cands = {}
            for n in chosen:
                if n in CUBIC_LIB:
                    kind, a = CUBIC_LIB[n]
                    cands[n] = [(f"N={N}", lab, d) for N, lab, d in cubic_reflections(kind, a)]
                else:
                    cands[n] = [(f"I={I:.0f}", lab, d) for I, lab, d in pmg_reflections(pm[n]())]
            if cif is not None:
                try:
                    from pymatgen.core import Structure
                    s = Structure.from_str(cif.getvalue().decode(), fmt="cif")
                    cands[f"CIF: {s.composition.reduced_formula}"] = [
                        (f"I={I:.0f}", lab, d) for I, lab, d in pmg_reflections(s)]
                except Exception as e:
                    st.error(f"Could not read CIF: {e}")
            ref_tbl = None
            for name, refs in cands.items():
                m = match_rings(df["d (nm)"].values, refs, tol)
                n_ok = int((m["hkl"] != "-").sum())
                st.markdown(f"**{name}** — {n_ok}/{len(m)} rings matched")
                st.dataframe(m.drop(columns="info"), width='stretch', hide_index=True)
                if name in CUBIC_LIB and n_ok:
                    kind, a0 = CUBIC_LIB[name]
                    Nmap = {lab: N for N, lab, _ in cubic_reflections(kind, a0)}
                    aa = [row["d_meas (nm)"] * np.sqrt(Nmap[row["hkl"]]) * 10
                          for _, row in m.iterrows() if row["hkl"] in Nmap]
                    st.caption(f"Refined lattice parameter a = {np.mean(aa):.3f} Å (reference {a0} Å)")
                if ref_tbl is None and n_ok:
                    ref_tbl = m

    # ---- Spot patterns
    with t_spot:
        st.write("For single-crystal patterns. Set calibration, centre and masks first (mask the beam stop and text).")
        thr = st.slider("Spot threshold (% of strongest)", 1.0, 30.0, 4.0, 0.5)
        tl = st.slider("Length tolerance (%)", 1.0, 10.0, 5.0, 0.5)
        ta = st.slider("Angle tolerance (deg)", 1.0, 6.0, 3.0, 0.5)
        run = st.checkbox("Run spot analysis", value=False)
        try:
            if not run:
                raise StopIteration
            pts = sm.detect_spots(gray, valid, thr)
            B, c0, ok = sm.fit_lattice(pts, (cx, cy))
            m1, m2, ang = sm.cell(B / px_per_nm1)
            show = disp_rgb.copy()
            for p, good in zip(pts, ok):
                cv2.circle(show, (int(round(p[0])), int(round(p[1]))), max(4, w // 80),
                           (0, 255, 120) if good else (255, 80, 80), 1)
            for vec in B:
                cv2.arrowedLine(show, tuple(map(int, c0)), tuple(map(int, c0 + vec)), (255, 255, 0), 1)
            st.image(show, caption="Green = on lattice, red = unexplained", width='stretch')
            st.write(f"{ok.sum()}/{len(ok)} spots on lattice · d1 = {k_conv / m1:.4f} nm · "
                     f"d2 = {k_conv / m2:.4f} nm · angle = {ang:.1f}°")
            lib = sm.library()
            picks = st.multiselect("Phases to test", list(lib), default=list(lib))
            cands = {n: lib[n]() for n in picks}
            up_cif = st.file_uploader("Add a CIF", type=["cif"], key="spot_cif")
            if up_cif is not None:
                from pymatgen.core import Structure
                cands["CIF"] = Structure.from_str(up_cif.getvalue().decode(), fmt="cif")
            for name, s_ in cands.items():
                res = sm.match_zones(s_, (m1 / k_conv, m2 / k_conv, ang), tl, ta)
                n_fit = sum(r["fits calibration"] for r in res)
                st.markdown(f"**{name}**: {n_fit} zone(s) fit; {len(res) - n_fit} match in shape only")
                if res:
                    st.dataframe(pd.DataFrame(res[:5]), width='stretch', hide_index=True)
            st.caption("A shape-only match needs the calibration to be wrong by the listed factor.")
        except StopIteration:
            pass
        except ImportError:
            st.error("Spot matching needs pymatgen: pip install pymatgen")
        except Exception as e:
            st.warning(f"Spot analysis failed: {e}")

    # ---- Export
    with t_exp:
        if len(df):
            labels = [f"{d:.3f}nm" for d in df["d (nm)"]]
            ov = draw_overlay(disp_rgb, cx, cy, df["R (px)"].values, labels, None)
            st.image(ov, caption="Detected rings", width='stretch')
            ok, buf = cv2.imencode(".png", cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
            st.download_button("Download annotated PNG", buf.tobytes(), "saed_overlay.png", "image/png")
            settings = dict(crop=[x0, y0, x1, y1], bar_px=bar_px, bar_val=bar_val, unit=bar_unit,
                            convention=conv, centre=[cx, cy], rmin=rmin, rmax=rmax,
                            rects=rects_txt, poly=poly_txt, prom=prom)
            st.download_button("Save settings (JSON)", json.dumps(settings, default=float, indent=2),
                               "saed_settings.json", "application/json")
        else:
            st.info("Detect rings first.")


if __name__ == "__main__":
    main()
