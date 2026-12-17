"""Checks against known results. Run: .venv\\Scripts\\python test_network.py"""
from pathlib import Path
import numpy as np, pandas as pd, tomllib
import network as nw

here = Path(__file__).parent
cfg = tomllib.loads((here / "config.toml").read_text(encoding="utf-8"))
t = nw.read_table(str(here / "../19_08_halof_200_new.dat"))
cols = {k: t.columns[v - 1] for k, v in cfg["columns"].items()}
pos, mass, bad = nw.to_catalogue(t, cols, "box fraction", 150.0, .678)
assert len(pos) == 1200 and bad == 0
net = nw.build_network(nw.select_halos(pos, mass, 1e11)[0], 11.8)
har, sampled = nw.harmonic_centrality(net)
ref = pd.read_csv(here / "../anton_centralities.csv", sep=r"\s+")
assert not sampled
assert (np.sort(net.degree) == np.sort(ref.degree)).all()
assert np.allclose(np.sort(har), np.sort(ref.harmonic), atol=1e-9)
assert net.sizes.max() == 260
assert nw.build_network(nw.select_halos(pos, mass, 5e11)[0], 13.6).n == 636
# the sample gives the same values as the exact calculation
s, flag = nw.harmonic_centrality(net, exact_up_to=100, sample=50)
pick = np.random.default_rng(0).choice(net.n, 50, replace=False)
assert flag and np.allclose(s, har[pick])
# link rule: equal distance counts; periodic joins across the edge; empty selection is safe
p = np.array([[1., 0, 0], [4., 0, 0], [149., 0, 0]])
assert len(nw.build_network(p, 3.0).links) == 1 and len(nw.build_network(p, 3.0, 150.0).links) == 2
assert nw.summary(nw.build_network(p[:0], 3.0), 3.0, 150)["Halos"] == 0
try:
    nw.build_network(pos, 100, max_links=1000); raise SystemExit("limit not enforced")
except nw.TooManyLinks:
    pass
# headers and commas
c = nw.read_table(b"px,py,pz,m\n0.1,0.2,0.3,1e12\n0.4,0.5,bad,1e12\n")
q = nw.to_catalogue(c, dict(x="px", y="py", z="pz", mass="m"), "Mpc", 150, .678)
assert len(q[0]) == 1 and q[2] == 1
print("All checks passed: matches Anton's table for all 1200 halos.")
