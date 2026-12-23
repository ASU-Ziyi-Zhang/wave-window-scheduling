"""Shared pieces of the calibration: units and limits, the recorded or synthetic platoon, the car-following model of the
human drivers (IDM), the r-Safety spacing and the ACC, and two measures.

Units: m, s, m/s. Positions are antenna positions; the net gap is dx - L_EFF.
"""
import json
import os
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
DATA = pathlib.Path(os.environ.get("W2S_DATA", ROOT / "data" / "synthetic"))    # NS_run1.csv ... NS_run5.csv
OUT = ROOT / "results"
DT, L_EFF = 0.1, 4.5                                   # time step (s), effective vehicle length (m)
KMH = 1 / 3.6
A_MIN, A_MAX, J_MAX, G_MIN = -3.5, 2.0, 5.0, 2.0       # vehicle limits, shared by all controllers
KG, KD = 0.5, 1.8                                      # ACC gains on the spacing (1/s^2) and the relative speed (1/s)


def load_run(run):
    """t (s), ids (platoon order), x {id: m}, v {id: m/s}; gaps in a record are filled by linear interpolation."""
    df = pd.read_csv(DATA / f"NS_run{run}.csv")
    t = np.arange(len(df)) * DT
    x, v, ids = {}, {}, []
    for k in range(1, 26):
        vc, xc = ("1#V(km/h)", "1#S(m)") if k == 1 else (f"{k}#V", f"{k}#S")
        if vc not in df or df[vc].isna().all():
            continue
        vv, xx = df[vc].values.astype(float), df[xc].values.astype(float)
        i = np.arange(len(vv))
        for arr in (vv, xx):
            m = np.isfinite(arr)
            arr[~m] = np.interp(i[~m], i[m], arr[m])
        x[k], v[k] = xx, vv * KMH
        ids.append(k)
    return t, ids, x, v


def idm_acc(th, gap, v, vp):
    """IDM acceleration; th is a dict of arrays or floats (v0, T, s0, a, b)."""
    gap = np.maximum(gap, 0.1)
    s_star = th["s0"] + np.maximum(0.0, v * th["T"] + v * (v - vp) / (2 * np.sqrt(th["a"] * th["b"])))
    return th["a"] * (1 - (np.maximum(v, 0) / th["v0"]) ** 4 - (s_star / gap) ** 2)


class RSafety:
    def __init__(self, d0, tau_h, r, a_ref):
        self.d0, self.tau_h, self.r, self.a_ref = d0, tau_h, r, a_ref

    def rb(self, v):
        return self.r * v * v / (2 * self.a_ref)

    def sr(self, v):
        return self.d0 + self.tau_h * v + self.rb(v)


def recorded_spacing():
    """The r-Safety spacing with the published parameters."""
    p = json.loads((CONFIG / "population_idm.json").read_text())["rsafety"]
    return RSafety(**{k: p[k] for k in ("d0", "tau_h", "r", "a_ref")})


def acc(rs, gap, v, vp, kg, kd):
    return np.clip(kg * (gap - rs.sr(v)) + kd * (vp - v), A_MIN, A_MAX)


def safety_filter(u, gap, v, vp, b_lead=3.5, b_own=3.0):
    """Keep the gap above G_MIN when the predecessor brakes at b_lead and the CAV, after one step, at b_own."""
    v1 = np.maximum(v + u * DT, 0)
    g1 = gap + (vp - 0.5 * (v + v1)) * DT
    need = G_MIN + v1 ** 2 / (2 * b_own) - vp ** 2 / (2 * b_lead)
    if np.all(g1 >= need):
        return u
    # largest u that satisfies the condition, by bisection on a scalar (called per vehicle)
    lo, hi = A_MIN - 2.0, u
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        v1 = max(v + mid * DT, 0); g1 = gap + (vp - 0.5 * (v + v1)) * DT
        if g1 >= G_MIN + v1 ** 2 / (2 * b_own) - vp ** 2 / (2 * b_lead):
            lo = mid
        else:
            hi = mid
    return lo


def leader_transitions(v):
    """Changes of speed between two plateaus of a vehicle: (index where the old plateau ends, old speed, new speed)."""
    vl = v * 3.6
    W, lev, i = 100, [], 0
    while i + W < len(vl):
        seg = vl[i:i + W]
        if seg.max() - seg.min() < 3.0:
            j = i + W
            while j < len(vl) and abs(vl[j] - seg.mean()) < 2.0:
                j += 1
            lev.append((i, j, vl[i:j].mean())); i = j
        else:
            i += 10
    out = []
    for k in range(len(lev) - 1):
        a, b = lev[k][2], lev[k + 1][2]
        if abs(b - a) > 5 and min(a, b) > 2:
            out.append((lev[k][1], a * KMH, b * KMH))
    return out


def band_energy(a, lo, hi):
    """Energy of an acceleration segment in the band lo <= f < hi (Hz), Hann window."""
    seg = (a - np.mean(a)) * np.hanning(len(a))
    F, f = np.fft.rfft(seg) * DT, np.fft.rfftfreq(len(a), DT)
    m = (f >= lo) & (f < hi)
    return float(2 * np.sum(np.abs(F[m]) ** 2) * (f[1] - f[0]))
