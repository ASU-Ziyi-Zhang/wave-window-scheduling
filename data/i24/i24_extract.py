"""Stream an I-24 MOTION INCEPTION day and keep one direction inside a time window.

Output (npz): per record id, first 0.1-s grid index g0 and length; concatenated
x (m, along travel), y (ft, lateral as given), v (m/s, from positions).
Usage: python -I i24_extract.py <day.json> <out.npz> <direction -1|1> <t_start_unix> <t_end_unix>
"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from i24_stream import iter_objs
src, out, DIR, T0, T1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
FT, DT = 0.3048, 0.1
ids, g0s, lens, X, Y, V = [], [], [], [], [], []
tic = time.time()
for k, o in enumerate(iter_objs(src)):
    if o['direction'] != DIR or o['last_timestamp'] < T0 or o['first_timestamp'] > T1: continue
    t = np.asarray(o['timestamp']); x = np.asarray(o['x_position']) * FT * DIR; y = np.asarray(o['y_position'])
    if t[-1] - t[0] < 1.0 or len(t) < 5: continue
    v = np.gradient(x, t)
    g = np.arange(np.ceil(t[0] / DT), np.floor(t[-1] / DT) + 1).astype(np.int64)
    tg = g * DT
    ids.append(k); g0s.append(g[0]); lens.append(len(g))
    X.append(np.interp(tg, t, x).astype(np.float64)); Y.append(np.interp(tg, t, y).astype(np.float32)); V.append(np.interp(tg, t, v).astype(np.float32))
    if len(ids) % 50000 == 0: print(len(ids), 'kept after', k, 'records', round(time.time() - tic), 's', flush=True)
np.savez(out, ids=np.array(ids), g0=np.array(g0s), n=np.array(lens), x=np.concatenate(X), y=np.concatenate(Y), v=np.concatenate(V))
print('done: kept', len(ids), 'of', k + 1, 'records in', round(time.time() - tic), 's')
