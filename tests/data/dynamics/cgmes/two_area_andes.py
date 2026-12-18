"""Writes two_area_andes.csv: ANDES's answer for the two-area grid.

A fault at bus 8 at 1.0 s, cleared at 1.1 s by tripping Line_8, one of the two lines to bus 9.
Run once, with ANDES 2.0.0, on VeraGrid's benchmarks/dynamics_andes/kundur_ieee_no_shunt.json:

    python3 two_area_andes.py kundur_ieee_no_shunt.json two_area_andes.csv

It prints how far halving the step moves each curve, which is how exact they are.
"""

import csv
import sys

import andes
import numpy as np
src, out = sys.argv[1:3]
andes.config_logger(30)
def run(step):
    ss = andes.load(src, setup=False, no_output=True, default_config=True)
    ss.add('Fault', dict(bus=8, tf=1.0, tc=1.1, xf=1e-4, rf=0.0))
    ss.add('Toggle', dict(model='Line', dev='Line_8', t=1.1))
    ss.setup()
    ss.PFlow.config.tol = 1e-10
    assert ss.PFlow.run()
    ss.TDS.config.tf = 10.0; ss.TDS.config.tstep = step; ss.TDS.config.fixt = 1; ss.TDS.config.shrinkt = 0
    ss.TDS.config.tol = 1e-9; ss.TDS.config.no_tqdm = 1
    print('p2z', ss.PQ.config.p2z, 'q2z', ss.PQ.config.q2z, 'method', ss.TDS.config.method)
    assert ss.TDS.run()
    t = np.array(ss.dae.ts.t); x = ss.dae.ts.x; y = ss.dae.ts.y
    cols = {f'delta{i+1}': x[:, ss.GENCLS.delta.a[i]] for i in range(4)}
    cols |= {f'omega{i+1}': x[:, ss.GENCLS.omega.a[i]] for i in range(4)}
    cols |= {f'v{i+1}': y[:, ss.Bus.v.a[i]] for i in range(11)}
    return t, cols, ss
t, c, ss = run(0.001); t2, c2, _ = run(0.0005)
print(andes.__version__, len(t), t[-1])
grid = [round(0.05*k, 2) for k in range(201)]
grid = [g for g in grid if g not in (1.0, 1.1)]
ip = lambda t, v, g: np.interp(g, t, v)
for k in c: print(k, 'halving the step moves it by', max(abs(ip(t, c[k], g)-ip(t2, c2[k], g)) for g in grid))
with open(out, 'w', newline='') as f:
    w = csv.writer(f, delimiter=';', lineterminator='\n'); w.writerow(['time', *c2])
    for g in grid: w.writerow([f'{g:.2f}', *(f'{ip(t2, c2[k], g):.9f}' for k in c2)])
