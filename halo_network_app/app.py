"""Halo network explorer. Run: .venv\\Scripts\\python -m streamlit run app.py"""
import hashlib
import math
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.stats import ks_2samp

import network as nw

HERE = Path(__file__).parent
CFG = tomllib.loads((HERE / "config.toml").read_text(encoding="utf-8"))
U, REF, LIM = CFG["units"], CFG["reference"], CFG["limits"]
SYNTHETIC = "Synthetic example (invented points, not a simulation)"

# Blue always means "linking length changes", orange always means "mass cut changes".
BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0a2c5c"]
ORANGES = ["#f7a67c", "#f47230", "#d2551a", "#a8400f", "#7c2d08", "#4f1c04"]
C_LARGEST, C_GROUP, C_ISOLATED = "#257de0", "#f47230", "#9c9c9c"
MAX_COMPARE = 6

def show_mass(m):
    """Masses in units of 1e11, e.g. 5e11, 10e11, 15e11."""
    return f"{m / 1e11:.4g}e11" if 1e10 <= m < 1e15 else f"{m:.3g}"


st.set_page_config(page_title="Halo network explorer", layout="wide")


# ------------------------------------------------------------ cached work
@st.cache_data(show_spinner="Reading catalogue...", max_entries=5)
def read_path(path, modified):
    return nw.read_table(path)


@st.cache_data(show_spinner="Reading catalogue...", max_entries=3)
def read_upload(key, _raw):
    return nw.read_table(_raw)


@st.cache_data(show_spinner="Finding links...", max_entries=40)
def get_network(key, mass_cut, length, periodic, _pos, _mass, box):
    pos, _ = nw.select_halos(_pos, _mass, mass_cut)
    return nw.build_network(pos, length, box if periodic else None, LIM["max_links"])


@st.cache_data(show_spinner="Computing harmonic centrality...", max_entries=40)
def get_harmonic(key, mass_cut, length, periodic, _net):
    return nw.harmonic_centrality(_net, LIM["exact_centrality_halos"], LIM["centrality_sample"])


@st.cache_data(show_spinner="Finding links...", max_entries=60)
def run_network(key, mass_cut, n_keep, length, periodic, _pos, _mass, box):
    """Network of the n_keep heaviest halos above the cut (positions are sorted by mass)."""
    p = nw.select_halos(_pos, _mass, mass_cut)[0][:n_keep]
    return nw.build_network(p, length, box if periodic else None, LIM["max_links"])


@st.cache_data(show_spinner="Computing harmonic centrality...", max_entries=60)
def run_harmonic(key, mass_cut, n_keep, length, periodic, _net):
    return nw.harmonic_centrality(_net, LIM["exact_centrality_halos"], LIM["centrality_sample"])


@st.cache_data(show_spinner="Computing the LCC curve...", max_entries=60)
def lcc_curve(key, mass_cut, n_keep, lengths, periodic, _pos, _mass, box):
    """LCC fraction at each length; the curve stops where there would be too many links."""
    p = nw.select_halos(_pos, _mass, mass_cut)[0][:n_keep]
    out = []
    for l in lengths:
        try:
            out.append(nw.build_network(p, l, box if periodic else None, LIM["max_links"]).sizes.max() / len(p))
        except nw.TooManyLinks:
            break
    return out


def parse_list(text, low, high, what):
    """Numbers separated by commas or spaces; reports anything it leaves out."""
    values, bad = [], []
    for part in text.replace(",", " ").replace(";", " ").split():
        try:
            v = float(part)
            (values if low <= v <= high else bad).append(v if low <= v <= high else part)
        except ValueError:
            bad.append(part)
    values = sorted(set(values))
    if bad:
        st.warning(f"Left out of the {what} list: {', '.join(map(str, bad))}. Use numbers from {low:g} to {high:g}.")
    if len(values) > MAX_COMPARE:
        st.warning(f"Only the first {MAX_COMPARE} {what} values are shown.")
    return values[:MAX_COMPARE]


# Keep what was typed in one view when switching to another.
DEFAULTS = {"list_l": ", ".join(f"{v:g}" for v in CFG["compare"]["linking_lengths_mpc"]),
            "list_m": ", ".join(show_mass(v) for v in CFG["compare"]["mass_cuts"]),
            "m0": float(REF["mass_cut"]), "l0": float(REF["linking_length_mpc"])}
for k, v in DEFAULTS.items():
    st.session_state[k] = st.session_state.get(k, v)
for k in [k for k in st.session_state if k == "equal" or str(k).startswith("runs-")]:
    st.session_state[k] = st.session_state[k]


# ------------------------------------------------------------ sidebar: controls first, data below
side = st.sidebar
side.title("Controls")
controls = side.container()
side.divider()
side.subheader("Data")

menu = {}
for name, p in CFG["catalogues"].items():
    path = Path(p) if Path(p).is_absolute() else HERE / p
    if path.is_file():
        menu[name] = path
choice = side.selectbox("Catalogue", [*menu, SYNTHETIC],
                        help="The list comes from config.toml. Files that cannot be found are hidden.")
upload = side.file_uploader("Or load your own text table", type=["dat", "txt", "csv", "tsv"])

box, h, unit, length_type = U["box_size_mpc"], U["h"], U["position_unit"], U["length_type"]
synthetic = upload is None and choice == SYNTHETIC
dropped = 0
if synthetic:
    pos, mass = nw.synthetic_catalogue(box)
    data_key, data_name = f"synthetic-{box}", "SYNTHETIC example"
else:
    try:
        if upload is not None:
            raw = upload.getvalue()
            file_key, data_name = hashlib.md5(raw).hexdigest(), upload.name
            table = read_upload(file_key, raw)
        else:
            path = menu[choice]
            file_key, data_name = f"{path}-{path.stat().st_mtime}", choice
            table = read_path(str(path), path.stat().st_mtime)
    except Exception as err:
        st.error(f"This file could not be read as a table of numbers: {err}")
        st.stop()
    if table.shape[1] < 4:
        st.error("This file has fewer than 4 columns. The app needs x, y, z and mass.")
        st.stop()
    with side.expander("Columns and units", expanded=upload is not None):
        names = list(table.columns)
        cols = {}
        for k, text in dict(x="x position", y="y position", z="z position", mass="Mass").items():
            want = CFG["columns"][k]
            idx = want - 1 if isinstance(want, int) else names.index(want) if want in names else 0
            cols[k] = st.selectbox(text, names, index=min(idx, len(names) - 1), key=f"{k}-{file_key}")
        units = ["box fraction", "Mpc", "Mpc/h"]
        unit = st.selectbox("Positions are given in", units, index=units.index(unit))
        box = st.number_input("Box side (Mpc)", 0.001, value=float(box))
        types = ["comoving", "physical"]
        length_type = st.selectbox("These Mpc are", types, index=types.index(length_type),
                                   help="This is a label only. It does not rescale anything.")
    if len(set(cols.values())) < 4:
        st.error("The same column is used twice. Choose four different columns under 'Columns and units'.")
        st.stop()
    pos, mass, dropped = nw.to_catalogue(table, cols, unit, box, h)
    data_key = f"{file_key}-{cols}-{unit}-{box}"
if len(pos) < 2:
    st.error("Fewer than 2 usable halos. Check the column choices under 'Columns and units'.")
    st.stop()
periodic = side.checkbox("Link across the box edges (periodic)", value=False,
                         help="Off = isolated box, as in all your earlier results.")
outside = bool((pos < -1e-9).any() or (pos > box * (1 + 1e-9)).any())
if outside and periodic:
    side.error("Some halos lie outside the box, so periodic linking is off. Check the units and box side.")
    periodic = False

with controls:
    st.markdown("**1. Mass cut** (which halos)")
    top = mass[min(9, len(mass) - 1)]      # leaves about 10 halos
    start, step = float(REF["mass_cut"]), float(REF["mass_step"])
    count = int(top / step)
    if 2 <= count <= 1000:                 # 1e11, 5e11, 10e11, 15e11, ...
        steps = sorted({start, *(step * k for k in range(1, count + 1))})
        steps = [v for v in steps if v < top]
    else:                                  # masses on a very different scale: 30 evenly spaced steps on a log scale
        steps = [float(v) for v in np.geomspace(mass.min() * .9, top, 30)]
    wanted = st.session_state.get("last_mass", REF["mass_cut"])
    key = f"mass-{steps[0]}-{steps[-1]}"
    if key not in st.session_state:        # new catalogue: keep the user's setting
        st.session_state[key] = min(steps, key=lambda v: abs(math.log(v / wanted)))
    mass_cut = st.select_slider("Minimum mass", steps, key=key, format_func=show_mass)
    st.session_state["last_mass"] = mass_cut
    st.caption(f"M > {show_mass(mass_cut)} {U['mass_unit']}")
    kept = mass[mass > mass_cut]
    st.caption(f"Lightest halo in the file: {show_mass(mass.min())}. Lightest halo kept: "
               f"{show_mass(kept.min()) if len(kept) else 'none'}. Cuts between two halo masses give the same result.")
    st.markdown("**2. Linking length** (which links)")
    lmax = float(max(1, round(box / 5)))
    lkey = f"length-{lmax}"
    if lkey not in st.session_state:
        st.session_state[lkey] = float(np.clip(st.session_state.get("last_length", REF["linking_length_mpc"]), lmax / 100, lmax))
    length = st.slider(f"Maximum distance ({length_type} Mpc)", round(lmax / 100, 2), lmax,
                       step=round(lmax / 300, 3), key=lkey)
    st.session_state["last_length"] = length
    st.caption(f"{length:.4g} Mpc = {length * h:.3g} Mpc/h (h = {h})")

# ------------------------------------------------------------ main page
args = dict(periodic=periodic, _pos=pos, _mass=mass, box=box)


def network(m, l):
    return get_network(data_key, m, l, **args)


st.title("Halo network explorer")
if synthetic:
    st.warning("**Synthetic data.** These points are invented to try the app. They are not a simulation.")
st.markdown(f"**{data_name}** · M > {show_mass(mass_cut)} {U['mass_unit']} · links up to {length:.4g} {length_type} Mpc")
if dropped:
    st.warning(f"{dropped:,} rows were skipped because a position or mass was missing or not positive.")
if outside and not synthetic:
    st.warning("Some positions fall outside the box. Check 'Positions are given in' and 'Box side'.")

try:
    net = network(mass_cut, length)
except nw.TooManyLinks as err:
    st.error(f"This setting would make {err}. Raise the mass cut or shorten the linking length.")
    st.stop()
s = nw.summary(net, length, box)
for c, (name, text) in zip(st.columns(5), {
        "Halos": f"{s['Halos']:,}", "Links": f"{s['Links']:,}", "Mean degree": f"{s['Mean degree']:.2f}",
        "Groups": f"{s['Groups']:,}", "Largest group": f"{s['Largest group']:,}"}.items()):
    c.metric(name, text)
st.caption(f"Largest group: {s['Largest group (% of halos)']:.1f}% of the selected halos. "
           f"Isolated halos, counted as groups of one: {s['Isolated halos']:,}. These numbers always use every selected halo.")

view = st.segmented_control("View", ["Network", "CDF plots", "LCC vs linking length", "Change linking length",
                                     "Change mass cut", "Separate the effects", "Assumptions"], default="Network", label_visibility="collapsed") or "Network"


def style(fig, height=430, **kw):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      legend=dict(orientation="h", y=-.22, x=0), font_color="#191919", **kw)
    fig.update_xaxes(gridcolor="#e8e8e8", zeroline=False)
    fig.update_yaxes(gridcolor="#e8e8e8", zeroline=False)
    return fig


def draw_network():
    a, b = st.columns([1, 2])
    flat = a.radio("Plot", ["3D", "2D (x-y)"], horizontal=True) != "3D"
    limit = b.slider("Most halos to draw", 200, 5000, 2000, 100)
    p, _ = nw.select_halos(pos, mass, mass_cut)
    rng = np.random.default_rng(0)
    shown = np.zeros(net.n, bool)
    shown[rng.choice(net.n, min(limit, net.n), replace=False)] = True
    links = net.links[shown[net.links].all(axis=1)]
    if periodic:    # a link through the box edge would be drawn as a false line across the box
        links = links[(np.abs(p[links[:, 0]] - p[links[:, 1]]) <= box / 2).all(axis=1)]
    available = len(links)
    if available > LIM["drawn_links"]:
        links = links[rng.choice(available, LIM["drawn_links"], replace=False)]
    if shown.all() and len(links) == len(net.links):
        st.caption("Complete picture: every selected halo and every link is drawn.")
    else:
        st.info(f"**Simplified picture:** {shown.sum():,} of {net.n:,} halos and {len(links):,} of {len(net.links):,} "
                "links are drawn (random selection" + ("; links across the box edge are left out" if periodic else "")
                + "). Colours and all numbers still use the full network.")
    if flat:
        st.caption("2D view: depth (z) is flattened, so halos that look close may be far apart.")

    in_largest = (net.component == net.largest) & (net.degree > 0)
    Scatter = go.Scattergl if flat else go.Scatter3d
    xyz = (lambda q: dict(x=q[:, 0], y=q[:, 1])) if flat else (lambda q: dict(x=q[:, 0], y=q[:, 1], z=q[:, 2]))
    fig = go.Figure()
    big = in_largest[links[:, 0]] if len(links) else np.zeros(0, bool)
    for sel, colour in [(~big, C_GROUP), (big, C_LARGEST)]:
        e = links[sel]
        line = np.full((3 * len(e), 3), np.nan)
        line[0::3], line[1::3] = p[e[:, 0]], p[e[:, 1]]
        fig.add_trace(Scatter(**xyz(line), mode="lines", line=dict(color=colour, width=1.2 if flat else 2.5), opacity=.4 if flat else .6,
                              hoverinfo="skip", showlegend=False))
    for sel, name, colour in [(net.degree == 0, "Isolated halos", C_ISOLATED),
                              ((net.degree > 0) & ~in_largest, "Other groups", C_GROUP),
                              (in_largest, "Largest group", C_LARGEST)]:
        i = np.flatnonzero(sel & shown)
        info = np.c_[mass[i], net.degree[i], net.sizes[net.component[i]]]
        fig.add_trace(Scatter(**xyz(p[i]), mode="markers", name=f"{name} ({sel.sum():,})", customdata=info,
                              marker=dict(size=5 if flat else 3, color=colour),
                              hovertemplate="Mass %{customdata[0]:.3g}<br>Links %{customdata[1]}<br>"
                                            "Group size %{customdata[2]}<extra></extra>"))
    style(fig, 680, uirevision="keep")
    fig.update_layout(legend=dict(y=1.04, x=0, itemsizing="constant"))
    if flat:
        fig.update_xaxes(title=f"x ({length_type} Mpc)", constrain="domain")
        fig.update_yaxes(title=f"y ({length_type} Mpc)", scaleanchor="x")
    else:
        fig.update_layout(scene=dict(aspectmode="data", **{f"{k}axis": dict(title=f"{k} (Mpc)", backgroundcolor="white",
                                     gridcolor="#e0e0e0") for k in "xyz"}))
    st.plotly_chart(fig, width="stretch")


def compare(settings, colours, axis_name, log_x, labels):
    """settings: list of (mass cut, linking length), of which only one varies."""
    nets, rows, skipped = [], [], []
    for (m, l), lab, col in zip(settings, labels, colours):
        try:
            k = network(m, l)
        except nw.TooManyLinks as err:
            skipped.append(f"{lab} ({err})")
            continue
        nets.append((m, l, lab, col, k))
        rows.append({axis_name: lab, **nw.summary(k, l, box)})
    if skipped:
        st.warning("Too many links, so not computed: " + "; ".join(skipped))
    if not nets:
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Mean degree": st.column_config.NumberColumn(format="%.2f"),
        "Largest group (% of halos)": st.column_config.NumberColumn(format="%.1f"),
        "Link / mean separation": st.column_config.NumberColumn(format="%.2f")})
    measure = st.radio("Distribution", ["Degree", "Harmonic centrality"], horizontal=True, key=axis_name)
    left, right = st.columns([3, 2])
    fig, any_sample = go.Figure(), False
    for m, l, lab, col, k in nets:
        if measure == "Degree":
            values = k.degree
        elif len(k.links) > LIM["centrality_max_links"]:
            left.warning(f"{lab}: {len(k.links):,} links is too many for harmonic centrality, so it is not drawn.")
            continue
        else:
            values, sampled = get_harmonic(data_key, m, l, periodic, k)
            any_sample |= sampled
        x, y = nw.cdf(values)
        if len(x):
            fig.add_trace(go.Scatter(x=x, y=y, name=lab, line=dict(color=col, width=2, shape="hv"),
                                     hovertemplate="%{x:.3g}: %{y:.0%} of halos at or below<extra>" + lab + "</extra>"))
    style(fig, title=f"{measure}: cumulative distribution", showlegend=True)
    fig.update_xaxes(title="Number of links per halo" if measure == "Degree" else "Harmonic centrality")
    fig.update_yaxes(title="Fraction of halos", range=[0, 1.02])
    left.plotly_chart(fig, width="stretch")
    if any_sample:
        left.info(f"Large networks: harmonic centrality is shown for a random sample of {LIM['centrality_sample']} halos.")
    xs = [m if log_x else l for m, l, *_ in nets]
    f2 = go.Figure(go.Scatter(x=xs, y=[r["Largest group (% of halos)"] for r in rows], mode="lines+markers",
                              line=dict(color="#666666", width=2), marker=dict(size=10, color=[n[3] for n in nets]),
                              hovertemplate="%{x:.4g}: %{y:.1f}%<extra></extra>"))
    style(f2, title="Size of the largest group")
    f2.update_xaxes(title=f"Minimum mass ({U['mass_unit']})" if log_x else f"Linking length ({length_type} Mpc)",
                    type="log" if log_x else "linear")
    if log_x:
        f2.update_xaxes(tickvals=xs, ticktext=[show_mass(x) for x in xs])
    f2.update_yaxes(title="% of selected halos", range=[0, 105])
    right.plotly_chart(f2, width="stretch")


def choose_runs():
    """Runs to compare: the catalogue picked in the sidebar first, then others from config.toml."""
    others = [n for n in menu if n != data_name]
    default = [n for n in CFG["runs_view"]["default"] if n in others] if data_name in menu else []
    a, b = st.columns([3, 1], vertical_alignment="bottom")
    key = f"runs-{data_name}"
    if key not in st.session_state:
        st.session_state[key] = default
    picked = a.multiselect("Compare with", others, max_selections=7, key=key)
    equal = b.checkbox("Same number of halos", key="equal",
                       help="Keeps the N heaviest halos in every run, where N is the smallest count after the mass cut.")
    runs = [dict(name=data_name, key=data_key, pos=pos, mass=mass, box=box)]
    for n in picked:
        path = menu[n]
        t = read_path(str(path), path.stat().st_mtime)
        c = {k: t.columns[v - 1] if isinstance(v, int) else v for k, v in CFG["columns"].items()}
        q, m, _ = nw.to_catalogue(t, c, U["position_unit"], U["box_size_mpc"], U["h"])
        runs.append(dict(name=n, key=f"{path}-{path.stat().st_mtime}-config", pos=q, mass=m, box=U["box_size_mpc"]))
    for r in runs:
        r["n"] = int((r["mass"] > mass_cut).sum())
        r["colour"], r["dash"] = CFG["styles"].get(r["name"], ["black", "solid"])
    empty = [r["name"] for r in runs if r["n"] == 0]
    if empty:
        st.warning("No halos above the mass cut: " + ", ".join(empty))
    runs = [r for r in runs if r["n"]]
    if equal and runs:
        for r in runs:
            r["n"] = min(q["n"] for q in runs)
    return runs, equal


def save_options(name):
    return {"toImageButtonOptions": dict(format="png", filename=name, scale=3), "displaylogo": False}


def short(name):
    return name.split(" (")[0]


def cdf_view():
    st.markdown("**Each run at your two slider settings.** A curve further left means lower values.")
    runs, equal = choose_runs()
    fig = make_subplots(1, 2, subplot_titles=["Degree CDF", "Harmonic centrality CDF"], horizontal_spacing=.1)
    rows, base, any_sample = [], None, False
    for r in runs:
        try:
            k = run_network(r["key"], mass_cut, r["n"], length, periodic, r["pos"], r["mass"], r["box"])
        except nw.TooManyLinks as err:
            st.warning(f"{r['name']}: {err}, so it is not drawn.")
            continue
        values = [k.degree, None]
        if len(k.links) <= LIM["centrality_max_links"]:
            values[1], sampled = run_harmonic(r["key"], mass_cut, r["n"], length, periodic, k)
            any_sample |= sampled
        else:
            st.warning(f"{r['name']}: too many links for harmonic centrality, so only degree is drawn.")
        for i, v in enumerate(values):
            if v is not None:
                x, y = nw.cdf(v)
                fig.add_trace(go.Scatter(x=x, y=y, name=short(r["name"]), legendgroup=r["name"], showlegend=i == 0,
                                         line=dict(color=r["colour"], dash=r["dash"], shape="hv",
                                                   width=3 if r is runs[0] else 2),
                                         hovertemplate="%{x:.3g}: %{y:.0%} of halos at or below<extra>"
                                                       + short(r["name"]) + "</extra>"), 1, i + 1)
        row = {"Run": r["name"], "Halos": k.n, "Links": len(k.links), "Groups": len(k.sizes),
               "Isolated halos": int((k.degree == 0).sum()), "Largest group": int(k.sizes.max()), "Median degree": float(np.median(values[0])),
               "Median harmonic": float(np.median(values[1])) if values[1] is not None else None}
        if r is runs[0]:
            base = values
        for name, i in (("KS degree", 0), ("KS harmonic", 1)):
            ok = r is not runs[0] and base and base[i] is not None and values[i] is not None
            # rounding: equal values that differ only by floating-point noise count as ties
            row[name] = float(ks_2samp(np.round(base[i], 9), np.round(values[i], 9), method="asymp").statistic) if ok else None
        rows.append(row)
    if not rows:
        return
    style(fig, 480, title=f"M > {show_mass(mass_cut)}, linking length {length:.4g} Mpc"
                          + (f", {runs[0]['n']:,} halos in every run" if equal else ""))
    fig.update_layout(margin=dict(t=80))
    fig.update_yaxes(range=[0, 1.02])
    fig.update_yaxes(title="Cumulative fraction", col=1)
    fig.update_xaxes(title="Node degree", rangemode="tozero", col=1)
    fig.update_xaxes(title="Harmonic centrality", rangemode="tozero", col=2)
    st.plotly_chart(fig, width="stretch", config=save_options(f"cdf_{length:.4g}Mpc_M{mass_cut:.1e}"))
    if any_sample:
        st.info(f"Large networks: harmonic centrality uses a random sample of {LIM['centrality_sample']} halos.")
    f = st.column_config.NumberColumn
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Median degree": f(format="%.1f"), "Median harmonic": f(format="%.1f"),
        "KS degree": f(format="%.2f"), "KS harmonic": f(format="%.2f")})
    st.caption(f"KS is the biggest vertical gap between a run's curve and **{short(runs[0]['name'])}** "
               "(the catalogue chosen in the sidebar): 0 means identical, 1 means completely different.")


def lcc_view():
    st.markdown("**LCC = largest connected component**, the largest group of linked halos, as a fraction of the run's halos. "
                "The mass cut slider applies here; the linking length slider only moves the red line.")
    runs, equal = choose_runs()
    a, b, step = CFG["runs_view"]["lcc_lengths_mpc"]
    lengths = tuple(float(v) for v in np.round(np.arange(a, b + step / 2, step), 6))
    fig, table, cut_short = go.Figure(), {"Linking length (Mpc)": lengths}, []
    for r in runs:
        y = lcc_curve(r["key"], mass_cut, r["n"], lengths, periodic, r["pos"], r["mass"], r["box"])
        if len(y) < len(lengths):
            cut_short.append(r["name"])
        table[r["name"]] = y + [None] * (len(lengths) - len(y))
        fig.add_trace(go.Scatter(x=lengths[:len(y)], y=y, name=f"{short(r['name'])} ({r['n']:,} halos)",
                                 mode="lines+markers", marker=dict(size=5),
                                 line=dict(color=r["colour"], dash=r["dash"], width=3.5 if r is runs[0] else 2),
                                 hovertemplate="%{y:.3f}<extra>" + short(r["name"]) + "</extra>"))
    if cut_short:
        st.info("The curve stops early because longer links would pass the link limit: " + ", ".join(cut_short))
    fig.add_vline(x=length, line=dict(color="red", dash="dash", width=1.5),
                  annotation_text=f"{length:.4g} Mpc", annotation_position="top left")
    style(fig, 560, title=f"LCC fraction vs linking length (M > {show_mass(mass_cut)}"
                          + (", same number of halos)" if equal else ")"), hovermode="x unified")
    fig.update_xaxes(title=f"Linking length ({length_type} Mpc)")
    fig.update_yaxes(title="LCC fraction", range=[0, 1.05])
    st.plotly_chart(fig, width="stretch", config=save_options(f"lcc_vs_linking_length_M{mass_cut:.1e}"))
    with st.expander("Show the numbers"):
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")


if view == "Network":
    draw_network()

elif view == "CDF plots":
    cdf_view()

elif view == "LCC vs linking length":
    lcc_view()

elif view == "Change linking length":
    st.markdown(f"**Only the linking length changes.** The mass cut stays at {show_mass(mass_cut)}, so every row has the same halos.")
    ls = parse_list(st.text_input(f"Linking lengths to compare ({length_type} Mpc)", key="list_l"), lmax / 100, lmax, "linking length")
    if ls:
        compare([(mass_cut, l) for l in ls], BLUES, "Linking length", False, [f"{l:g} Mpc" for l in ls])

elif view == "Change mass cut":
    st.markdown(f"**Only the mass cut changes.** The linking length stays at {length:.4g} Mpc, so the linking rule is the same in every row.")
    ms = parse_list(st.text_input(f"Mass cuts to compare ({U['mass_unit']})", key="list_m"), 1e-30, mass.max(), "mass cut")
    if ms:
        compare([(m, length) for m in ms], ORANGES, "Mass cut", True, [f"M > {show_mass(m)}" for m in ms])
        st.caption("A higher mass cut leaves fewer halos, further apart on average, so the same linking length joins fewer of them. "
                   "'Link / mean separation' shows this.")

elif view == "Separate the effects":
    st.markdown("Compares your slider settings with a starting point, changing **one thing at a time**.")
    a, b = st.columns(2)
    m0 = a.number_input(f"Starting mass cut ({U['mass_unit']})", min_value=0.0, format="%.2e", step=1e11, key="m0")
    l0 = b.number_input("Starting linking length (Mpc)", min_value=.001, key="l0")
    rows = []
    for name, m, l in [("Starting point", m0, l0), ("Only mass cut changed", mass_cut, l0),
                       ("Only linking length changed", m0, length), ("Both changed (your sliders)", mass_cut, length)]:
        try:
            rows.append({"Setting": name, "Mass cut": show_mass(m), "Linking length": f"{l:.4g} Mpc",
                         **nw.summary(network(m, l), l, box)})
        except nw.TooManyLinks:
            st.warning(f"{name}: too many links, not computed.")
    if np.isclose(m0, mass_cut) and np.isclose(l0, length):
        st.info("Your sliders are at the starting point, so all rows are the same. Move a slider to see its effect.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Mean degree": st.column_config.NumberColumn(format="%.2f"),
        "Largest group (% of halos)": st.column_config.NumberColumn(format="%.1f"),
        "Link / mean separation": st.column_config.NumberColumn(format="%.2f")})
    fig = go.Figure()
    grey = "#9c9c9c"
    for r in rows:
        col = {"Only mass cut changed": ORANGES[1], "Only linking length changed": BLUES[2]}.get(r["Setting"], grey)
        fig.add_trace(go.Bar(y=[r["Setting"]], x=[r["Mean degree"]], orientation="h", marker_color=col, width=.55,
                             text=[f"{r['Mean degree']:.2f}"], textposition="outside", showlegend=False,
                             hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    style(fig, 280, title="Mean degree")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    st.caption("The two single changes do not have to add up to the combined change, because the two settings affect each other.")

else:
    density = net.n / box ** 3
    st.markdown(f"""
**Linking rule.** Two halos are linked if the straight-line distance between their centres is **less than or equal to**
the linking length. Links have no direction or strength. A group is a set of halos joined by any chain of links.
The box is treated as **{"periodic: distances wrap around the edges" if periodic else "isolated: no links across the edges"}**.

| | Used here |
|---|---|
| Catalogue | {data_name} |
| Positions | {"generated in Mpc" if synthetic else f"read as {unit}, converted to Mpc"} |
| Box side | {box:g} {length_type} Mpc |
| Linking length | {length:.4g} **{length_type}** Mpc, not divided by the halo spacing |
| Mass | {"invented" if synthetic else f"{U['mass_unit']}; {U['mass_definition']}"}; cut is strictly greater than |
| Snapshot | {"none" if synthetic else U["redshift_note"] + " (from config.toml)"} |
| Lightest halo in file | {mass.min():.3g} |
| Selected halo density | {density:.3g} per Mpc³ |
""")
    st.markdown("""
- **Link / mean separation** divides the linking length by (box volume / number of halos)^(1/3).
- **Harmonic centrality** adds 1/(number of steps) over all reachable halos. It isn't divided by the number of halos, so it grows with the size of the network.
- The comoving/physical setting is only a label. Change it if your positions use physical distances.
- Mass definition, snapshot and h come from `config.toml`. Update them when you load data from elsewhere.
""")
