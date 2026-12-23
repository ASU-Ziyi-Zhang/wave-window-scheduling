"""Selects the head vehicles from the extracted records (i24_extract.py): one row per record that keeps the rule.

Speeds are smoothed by a 2.1-s Savitzky-Golay filter. A change of speed lies between two turning points of the speed
that differ by at least 3 m/s, with no reversal above 20 % of the change inside it. A record is kept if it lasts at
least 40 s and has a change whose higher speed is at least 20 mph, that starts 15 s or later after the start of the
record (the platoon settles before it) and ends at least 12 s before its end.
Usage: python select_heads.py <records.npz> <heads.csv>
"""
import sys

import numpy as np
import pandas as pd

DT, MPH = 0.1, 2.23694
L_MIN, WARM, AFTER = 40.0, 15.0, 12.0                    # record, before and after the change (s)
TURN, DV, REV, V_HIGH = 2.0, 3.0, 0.2, 20.0              # turning point, change (m/s), reversal, higher speed (mph)


def smooth(v, window=21, order=3):
    """Savitzky-Golay filter on the 0.1-s grid."""
    h = window // 2
    s = np.arange(-h, h + 1) * DT
    c = np.linalg.pinv(np.vander(s, order + 1, increasing=True))[0]
    return np.convolve(np.pad(v, h, mode="edge"), c[::-1], "valid")


def turning_points(v, h=TURN):
    tp, hi, lo, d = [], 0, 0, 0
    for i in range(1, len(v)):
        if v[i] > v[hi]:
            hi = i
        if v[i] < v[lo]:
            lo = i
        if d >= 0 and v[i] < v[hi] - h and (d == 1 or v[hi] - v[lo] >= h):
            tp.append(hi)
            d, lo = -1, i
        elif d <= 0 and v[i] > v[lo] + h and (d == -1 or v[hi] - v[lo] >= h):
            tp.append(lo)
            d, hi = 1, i
    return tp


def changes(v):
    """(start, end, higher speed in mph) of every change of the record that keeps the rule."""
    t, out = turning_points(v), []
    for a, b in zip(t[:-1], t[1:]):
        w = v[a:b + 1]
        dv = w[-1] - w[0]
        if abs(dv) < DV or a * DT < WARM or (len(v) - b) * DT < AFTER:
            continue
        p = (w - w[0]) / dv
        high = float(max(w[0], w[-1])) * MPH
        if np.max(np.maximum.accumulate(p) - p) <= REV and high >= V_HIGH:
            out.append((a, b, high))
    return out


if __name__ == "__main__":
    Z = np.load(sys.argv[1])
    n, speed = Z["n"], Z["v"]
    off, rows = np.r_[0, np.cumsum(n)], []
    for i in np.flatnonzero(n >= int(L_MIN / DT)):
        v = np.maximum(smooth(speed[off[i]:off[i + 1]].astype(float)), 0)
        c = changes(v)
        if c:
            rows.append(dict(rec=int(i), L=len(v) * DT, vmean=float(v[int(WARM / DT):].mean()) * MPH,
                             vmax_ch=max(q[2] for q in c), nch=len(c)))
    d = pd.DataFrame(rows)
    d.to_csv(sys.argv[2], index=False)
    print(len(d), "records,", int(d.nch.sum()), "changes")
