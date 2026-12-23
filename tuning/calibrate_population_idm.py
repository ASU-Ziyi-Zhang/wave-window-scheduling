"""Step 2. The r-Safety spacing and the population IDM.

r-Safety spacing S_r(v) = d0 + tau_h v + r v^2 / (2 a_ref): r and a_ref are taken from Zhou and Zhang (2026); d0 and tau_h
are fitted to the gaps kept in quasi-steady following (|a| <= 0.3 m/s^2, both vehicles moving).
Population IDM: one IDM for all drivers. A CAV forecasts the human drivers ahead of it with this model, since it cannot
know the parameters of a single driver. For each run it is fitted on the other four, so no run is forecast with a
model that has seen it.
Run:  python tuning/calibrate_population_idm.py  -> results/population_idm.json
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import least_squares

from calibrate_idm import BOUNDS, NAMES, OUT, RUNS, V0, chunks, simulate
from car_following import DT, L_EFF

R, A_REF = 0.307, 3.4138


def rsafety_fit():
    G, V = [], []
    for r, (t, ids, x, v) in RUNS.items():
        for vid in ids[1:]:
            p = vid - 1
            if p not in ids:
                continue
            a = np.gradient(v[vid]) / DT
            a = np.convolve(a, np.ones(10) / 10, mode="same")
            m = (np.abs(a) <= 0.3) & (v[vid] > 1.0) & (v[p] > 1.0)
            G.append((x[p] - x[vid] - L_EFF)[m]); V.append(v[vid][m])
    G, V = np.concatenate(G), np.concatenate(V)
    y = G - R * V ** 2 / (2 * A_REF)
    A = np.c_[np.ones_like(V), V]
    sol = least_squares(lambda p: A @ p - y, [3.0, 0.5], loss="huber", f_scale=2.0)
    d0, tau = map(float, sol.x)
    rmse = float(np.sqrt(np.mean((A @ sol.x - y) ** 2)))
    return dict(d0=d0, tau_h=tau, r=R, a_ref=A_REF, n_frames=int(len(V)), rmse=rmse)


def pop_idm(test_run):
    train = tuple(r for r in RUNS if r != test_run)
    data = [chunks(vid, train) for vid in range(2, 26)]
    data = [np.concatenate([d[i] for d in data if len(d[0])]) for i in range(4)]
    obs = data[0] - data[2] - L_EFF

    def res(p):
        th = dict(zip(NAMES, p), v0=V0)
        x, _ = simulate(th, *data)
        return ((data[0] - x - L_EFF) - obs)[:, ::10].ravel()
    lo = [BOUNDS[k][0] for k in NAMES]; hi = [BOUNDS[k][1] for k in NAMES]
    sol = least_squares(res, [0.8, 2.5, 1.3, 2.5], bounds=(lo, hi), loss="huber", f_scale=2.0, max_nfev=150)
    return test_run, dict(zip(NAMES, map(float, sol.x)), v0=V0)


if __name__ == "__main__":
    rs = rsafety_fit()
    print("r-Safety:", rs)
    with ProcessPoolExecutor(5) as ex:
        pops = dict(ex.map(pop_idm, RUNS))
    for k, v in pops.items():
        print("population IDM, test run", k, {q: round(w, 2) for q, w in v.items()})
    (OUT / "population_idm.json").write_text(json.dumps(dict(rsafety=rs, pop_idm={str(k): v for k, v in pops.items()}), indent=1))
