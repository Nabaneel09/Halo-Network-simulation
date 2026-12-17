"""Halo-network calculations. No display code here, so it can be reused in scripts.

Two separate steps:
  1. select_halos  - the MASS CUT decides which halos are nodes
  2. build_network - the LINKING LENGTH decides which nodes are joined
"""
import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


class TooManyLinks(Exception):
    pass


# ---------------------------------------------------------------- input
def read_table(source):
    """Read a text table (path or bytes): spaces, tabs, commas or semicolons, header optional."""
    raw = source if isinstance(source, bytes) else open(source, "rb").read()
    first = next((l for l in raw.decode("utf-8", "replace").splitlines()
                  if l.strip() and not l.lstrip().startswith("#")), "")
    sep = "," if "," in first else ";" if ";" in first else r"\s+"
    cells = first.split(sep) if sep != r"\s+" else first.split()
    try:
        [float(c) for c in cells if c.strip()]
        header = None
    except ValueError:
        header = 0
    table = pd.read_csv(io.BytesIO(raw), sep=sep, header=header, comment="#", skipinitialspace=True)
    if header is None:
        table.columns = [f"column {i + 1}" for i in range(table.shape[1])]
    table.columns = [str(c) for c in table.columns]
    return table


def to_catalogue(table, columns, position_unit, box_size, h):
    """Return positions in Mpc, masses (heaviest first) and the number of unusable rows."""
    d = table[[columns[k] for k in ("x", "y", "z", "mass")]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    good = np.isfinite(d).all(axis=1) & (d[:, 3] > 0)
    dropped = int((~good).sum())
    d = d[good]
    d = d[np.argsort(-d[:, 3], kind="stable")]
    scale = {"box fraction": box_size, "Mpc": 1.0, "Mpc/h": 1.0 / h}[position_unit]
    return d[:, :3] * scale, d[:, 3], dropped


def synthetic_catalogue(box_size=150.0, n=800, seed=1):
    """Invented clustered points. NOT a simulation: only for trying the app."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(0, box_size, (40, 3))
    clustered = centres[rng.integers(0, 40, n // 2)] + rng.normal(0, 6, (n // 2, 3))
    pos = np.vstack([clustered, rng.uniform(0, box_size, (n - n // 2, 3))]) % box_size
    mass = 2.5e11 * (1 - rng.random(n)) ** (-1 / 0.9)
    order = np.argsort(-mass)
    return pos[order], mass[order]


# ---------------------------------------------------------------- step 1: nodes
def select_halos(pos, mass, mass_cut):
    keep = mass > mass_cut
    return pos[keep], mass[keep]


# ---------------------------------------------------------------- step 2: links
@dataclass
class Network:
    n: int
    links: np.ndarray       # (number of links, 2): indices of the two halos
    degree: np.ndarray
    component: np.ndarray   # group number of each halo
    sizes: np.ndarray       # number of halos in each group

    @property
    def largest(self):
        return int(self.sizes.argmax()) if self.n else -1


def build_network(pos, linking_length, periodic_box=None, max_links=5_000_000):
    """Link every pair of halos with distance <= linking_length (same unit as pos)."""
    n = len(pos)
    if n == 0:
        e = np.empty(0, int)
        return Network(0, np.empty((0, 2), int), e, e, e)
    tree = cKDTree(pos % periodic_box if periodic_box else pos, boxsize=periodic_box)
    expected = (int(tree.count_neighbors(tree, linking_length)) - n) // 2
    if expected > max_links:
        raise TooManyLinks(f"{expected:,} links (limit {max_links:,})")
    links = tree.query_pairs(linking_length, output_type="ndarray")
    degree = np.bincount(links.ravel(), minlength=n)
    graph = coo_matrix((np.ones(len(links), np.int8), (links[:, 0], links[:, 1])), shape=(n, n))
    _, component = connected_components(graph, directed=False)
    return Network(n, links, degree, component, np.bincount(component))


def summary(net, linking_length, box_size):
    n = net.n
    separation = box_size / n ** (1 / 3) if n else np.nan
    return {
        "Halos": n,
        "Links": len(net.links),
        "Mean degree": net.degree.mean() if n else np.nan,
        "Groups": len(net.sizes),
        "Isolated halos": int((net.degree == 0).sum()),
        "Largest group": int(net.sizes.max()) if n else 0,
        "Largest group (% of halos)": 100 * net.sizes.max() / n if n else np.nan,
        "Link / mean separation": linking_length / separation if n else np.nan,
    }


def harmonic_centrality(net, exact_up_to=3000, sample=300, seed=0):
    """Sum of 1/(number of steps) to every reachable halo, as in NetworkX.

    Returns (values, is_sample). Above exact_up_to halos, only a random sample of halos
    gets a value, but each value is still exact (it uses the full network).
    """
    n = net.n
    if n == 0:
        return np.empty(0), False
    sampled = n > exact_up_to
    nodes = np.random.default_rng(seed).choice(n, min(sample, n), replace=False) if sampled else np.arange(n)
    a, b = net.links.T
    adj = coo_matrix((np.ones(2 * len(a), np.float32), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    out = np.zeros(len(nodes))
    for start in range(0, len(nodes), 256):
        block = nodes[start:start + 256]
        front = np.zeros((n, len(block)), np.float32)
        front[block, np.arange(len(block))] = 1
        seen = front > 0
        step = 0
        while True:
            step += 1
            new = (adj @ front > 0) & ~seen
            count = new.sum(axis=0)
            if not count.any():
                break
            out[start:start + len(block)] += count / step
            seen |= new
            front = new.astype(np.float32)
    return out, sampled


def cdf(values):
    x = np.sort(values)
    return x, np.arange(1, len(x) + 1) / len(x)
