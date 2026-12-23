"""Step 3. Weights of the linear MPC, one of the base controllers.

Rule: as smooth as possible at the spacing accuracy of the ACC. The MPC, without preview, and the ACC follow the same
recorded predecessors through every change of speed. For each set of weights: the accuracy is the rms deviation from the
r-Safety spacing, the smoothness is the energy of the acceleration in periods of 10-25 s, both relative to the ACC on
the same predecessor. Among the sets that are as accurate as the ACC on at least three quarters of the cases, the one
with the least energy (median) is taken. W2S plays no part in this choice.
Run:  python tuning/calibrate_mpc.py [workers] [--quick]  -> results/mpc_grid.csv, results/mpc_weights.json
"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from calibrate_idm import OUT, RUNS
from car_following import (A_MAX, A_MIN, DT, KD, KG, L_EFF, acc, band_energy, leader_transitions, recorded_spacing,
                           safety_filter)
from mpc import MPC, TM

RS = recorded_spacing()

GRID = [dict(qg=1.0, qv=qv, ra=ra, rj=rj) for qv, ra, rj in
        itertools.product((0.25, 1.0, 4.0), (0.25, 1.0, 4.0, 16.0), (0.25, 1.0, 4.0, 16.0))]
CARS = (5, 6, 7, 8)                            # predecessors
PRE, POST, HORIZON = 20.0, 90.0, 5.0           # s


def follow(xp, vp, mpc=None):
    """Spacing deviation and acceleration of a CAV that starts on its own spacing: ACC, or MPC if given."""
    x, v, a, n = xp[0] - L_EFF - RS.sr(vp[0]), vp[0], 0.0, int(HORIZON / TM)
    D, A, vmax = [], [], v
    for k in range(len(xp)):
        g = xp[k] - x - L_EFF
        if mpc is None:
            u = float(acc(RS, g, v, vp[k], KG, KD))
        else:                                  # the predecessor is assumed to hold its present speed
            j, _, _ = mpc.solve(x, v, a, xp[k] + vp[k] * TM * np.arange(1, n + 1), np.full(n, vp[k]), vmax)
            u = float(np.clip(a + j[0] * DT, A_MIN, A_MAX))
        u = float(safety_filter(u, g, v, vp[k]))
        D.append(g - RS.sr(v))
        A.append(u)
        v1 = max(v + u * DT, 0.0)
        x, v, a, vmax = x + 0.5 * (v + v1) * DT, v1, u, max(vmax, v1)
    return np.array(D), np.array(A)


def scores(xp, vp, mpc=None):
    d, a = follow(xp, vp, mpc)
    k = int(PRE / DT)
    return float(np.sqrt(np.mean(d[k:] ** 2))), float(band_energy(a[k - 50:], 0.04, 0.1))


def one(job):
    run, i, car = job
    t, ids, x, v = RUNS[run]
    tr = leader_transitions(v[1])
    k0 = tr[i][0] - int(PRE / DT)
    k1 = min(tr[i][0] + int(POST / DT), (tr[i + 1][0] if i + 1 < len(tr) else len(t)) - 50)
    xp, vp = x[car][k0:k1], v[car][k0:k1]
    r0, e0 = scores(xp, vp)
    out = []
    for g, w in enumerate(GRID):
        r, e = scores(xp, vp, MPC(RS, **w))
        out.append(dict(run=run, change=i, car=car, grid=g, **w, accuracy=r / r0, energy=e / e0))
    return out


if __name__ == "__main__":
    jobs = [(r, i, c) for r in RUNS for i, q in enumerate(leader_transitions(RUNS[r][3][1])) if q[0] > PRE / DT for c in CARS
            if c in RUNS[r][1]]
    if "--quick" in sys.argv:
        jobs = jobs[::12]                     # a few cases, to see it work (minutes)
    nw = next((int(q) for q in sys.argv[1:] if q.isdigit()), 8)
    print(len(jobs), "cases,", len(GRID), "sets of weights", flush=True)
    with ProcessPoolExecutor(nw) as ex:
        d = pd.DataFrame([r for rows in ex.map(one, jobs) for r in rows])
    d.to_csv(OUT / "mpc_grid.csv", index=False)
    g = d.groupby(["qg", "qv", "ra", "rj"])
    s = g[["accuracy", "energy"]].median()
    s["accuracy_q75"] = g.accuracy.quantile(0.75)
    s = s.sort_values("energy")
    print(s.round(3).to_string())
    ok = s[s.accuracy_q75 <= 1.001]
    if not len(ok):
        print("no set is as accurate as the ACC on three quarters of the cases; the most accurate one is taken")
        ok = s.sort_values("accuracy_q75")
    w = dict(zip(("qg", "qv", "ra", "rj"), map(float, ok.index[0])))
    (OUT / "mpc_weights.json").write_text(json.dumps(w, indent=1))
    print("chosen:", w)
