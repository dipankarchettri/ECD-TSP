"""Streamlit viewer — read-only display of EVRP-Dynamic working components."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import folium
    import streamlit as st
except ImportError as exc:
    raise ImportError(
        "The Streamlit viewer requires the viz extra. "
        "Install with: pip install -e '.[viz]'"
    ) from exc

from evrp.domain.entities import Instance
from evrp.model.energy import Arc, PhysicsModel
from evrp.optimise.lp_charging import solve_charging_lp, solve_charging_pwl
from evrp.optimise.types import CostWeights, Node, VehicleSpec
from evrp.paths import data_instances_dir

_H = 3600.0


# ── caching ──────────────────────────────────────────────────────────────


@st.cache_data
def load_prepared(path: str) -> dict:
    inst = Instance.from_json(path)
    nc, ns = len(inst.customers), len(inst.stations)
    route = _demo_route(inst, nc, ns)
    v = inst.vehicles[0]
    md = inst.metadata
    return dict(
        name=md.get("name"),
        seed=md.get("seed"),
        built_on=md.get("built_on"),
        routing=md.get("routing_provider"),
        elev_mode=md.get("elevation_mode"),
        feasibility=md.get("feasibility", {}),
        stn_meta=md.get("station_meta", {}),
        cust_stats=md.get("customer_stats", {}),
        bbox=md.get("bbox", {}),
        d_lat=inst.depot.coords.lat,
        d_lon=inst.depot.coords.lon,
        d_tw_s=inst.depot.tw_start_s,
        d_tw_e=inst.depot.tw_end_s,
        c_id=[c.id for c in inst.customers],
        c_lat=[c.coords.lat for c in inst.customers],
        c_lon=[c.coords.lon for c in inst.customers],
        c_dem=[c.demand_kg for c in inst.customers],
        c_svc=[c.service_time_s for c in inst.customers],
        c_tws=[c.tw_start for c in inst.customers],
        c_twe=[c.tw_end for c in inst.customers],
        c_tww=[c.tw_end - c.tw_start for c in inst.customers],
        s_id=[s.id for s in inst.stations],
        s_lat=[s.coords.lat for s in inst.stations],
        s_lon=[s.coords.lon for s in inst.stations],
        s_pow=[float(s.power_kw) for s in inst.stations],
        dist=inst.distance_m,
        dur=inst.duration_s,
        elev=inst.elevation_m,
        ed=inst.elevation_delta_m,
        nc=nc,
        ns=ns,
        v_cap=v.capacity_kwh,
        v_pl=v.payload_max_kg,
        v_smin=v.soc_min_frac,
        v_smax=v.soc_max_frac,
        v_si=v.soc_init_frac,
        v_se=v.soc_end_frac,
        route=route,
    )


def _demo_route(inst, nc, ns):
    """Greedy farthest-first with look-ahead station insertion. Deterministic, no OSRM."""
    physics = PhysicsModel()
    sb = 1 + nc
    cap = inst.vehicles[0].capacity_kwh
    budget = (
        (inst.vehicles[0].soc_max_frac - inst.vehicles[0].soc_min_frac) * cap * 0.45
    )
    d0 = inst.distance_m[0, 1 : nc + 1]
    top4 = sorted(int(i) + 1 for i in np.argsort(d0)[-4:])
    nodes, ae, at_ = [0], [], []
    acc = 0.0
    for ci in top4:
        p = nodes[-1]
        ed = (
            inst.elevation_delta_m[p, ci] if inst.elevation_delta_m is not None else 0.0
        )
        a = Arc(p, ci, inst.distance_m[p, ci], inst.duration_s[p, ci], ed)
        e_next = physics.arc_energy(a, 300.0, 22.0)
        if acc + e_next > budget:
            sd = inst.distance_m[p, sb : sb + ns]
            si = sb + int(np.argmin(sd))
            ed2 = (
                inst.elevation_delta_m[p, si]
                if inst.elevation_delta_m is not None
                else 0.0
            )
            sa = Arc(p, si, inst.distance_m[p, si], inst.duration_s[p, si], ed2)
            ae.append(physics.arc_energy(sa, 0.0, 22.0))
            at_.append(sa.duration_s)
            nodes.append(si)
            acc = 0.0
            p = si
            ed = (
                inst.elevation_delta_m[p, ci]
                if inst.elevation_delta_m is not None
                else 0.0
            )
            a = Arc(p, ci, inst.distance_m[p, ci], inst.duration_s[p, ci], ed)
            e_next = physics.arc_energy(a, 300.0, 22.0)
        ae.append(e_next)
        at_.append(a.duration_s)
        acc += e_next
        nodes.append(ci)
    last = nodes[-1]
    ed = inst.elevation_delta_m[last, 0] if inst.elevation_delta_m is not None else 0.0
    ra = Arc(last, 0, inst.distance_m[last, 0], inst.duration_s[last, 0], ed)
    ae.append(physics.arc_energy(ra, 0.0, 22.0))
    at_.append(ra.duration_s)
    nodes.append(0)
    return dict(node_indices=nodes, arc_energy=np.array(ae), arc_time=np.array(at_))


def _lp_nodes(d, route, power_kw, price, tw_tight):
    nodes = []
    nc, sb = d["nc"], 1 + d["nc"]
    for idx in route["node_indices"]:
        if idx == 0:
            nodes.append(Node("depot", service_time=0, tw_start=0, tw_end=8 * _H))
        elif idx <= nc:
            ci = idx - 1
            nodes.append(
                Node(
                    f"cust_{d['c_id'][ci]}",
                    service_time=d["c_svc"][ci],
                    tw_start=d["c_tws"][ci],
                    tw_end=d["c_tws"][ci] + d["c_tww"][ci] * tw_tight,
                )
            )
        else:
            nodes.append(
                Node(
                    f"stn_{d['s_id'][idx - sb]}",
                    is_station=True,
                    service_time=120,
                    power_kw=power_kw,
                    price=price,
                    tw_start=0,
                    tw_end=8 * _H,
                )
            )
    return nodes


# ── sidebar ──────────────────────────────────────────────────────────────


def _pick_instance():
    files = sorted(data_instances_dir().glob("*.json"))
    if not files:
        st.sidebar.error(
            "No instances in data/instances/. Run build_instance.py first."
        )
        st.stop()
    paths = [str(f) for f in files]
    return st.sidebar.selectbox("Instance", paths, format_func=lambda p: Path(p).name)


# ── map builders ─────────────────────────────────────────────────────────


def _build_map(d):
    m = folium.Map(
        location=[d["d_lat"], d["d_lon"]],
        zoom_start=12,
        control_scale=True,
        zoom_control=True,
        scroll_wheel_zoom=True,
    )
    cust_layer = folium.FeatureGroup(name="Customers", show=True)
    for i in range(d["nc"]):
        cls, col = _tw_class(d["c_tww"][i])
        tw_s = d["c_tws"][i] / 3600
        tw_e = d["c_twe"][i] / 3600
        pop = (
            f"<div style='font-family:sans-serif;font-size:13px;line-height:1.6;'>"
            f"<b style='font-size:14px;color:{col};'>Customer {d['c_id'][i]}</b><br>"
            f"<table style='border-collapse:collapse;width:100%;'>"
            f"<tr><td style='padding:1px 4px;color:#666;'>Demand</td>"
            f"<td style='padding:1px 4px;text-align:right;'><b>{d['c_dem'][i]:.0f} kg</b></td></tr>"
            f"<tr><td style='padding:1px 4px;color:#666;'>Service time</td>"
            f"<td style='padding:1px 4px;text-align:right;'>{d['c_svc'][i] / 60:.0f} min</td></tr>"
            f"<tr><td style='padding:1px 4px;color:#666;'>Time window</td>"
            f"<td style='padding:1px 4px;text-align:right;'>{tw_s:.1f}h – {tw_e:.1f}h</td></tr>"
            f"<tr><td style='padding:1px 4px;color:#666;'>Width</td>"
            f"<td style='padding:1px 4px;text-align:right;'><b>{d['c_tww'][i] / 3600:.2f}h</b></td></tr>"
            f"<tr><td style='padding:1px 4px;color:#666;'>Class</td>"
            f"<td style='padding:1px 4px;text-align:right;'><b>{cls}</b></td></tr>"
            f"<tr><td style='padding:1px 4px;color:#666;'>Coords</td>"
            f"<td style='padding:1px 4px;text-align:right;'>{d['c_lat'][i]:.5f}, {d['c_lon'][i]:.5f}</td></tr>"
            f"</table></div>"
        )
        folium.CircleMarker(
            location=(d["c_lat"][i], d["c_lon"][i]),
            radius=6,
            color=col,
            fill=True,
            fill_opacity=0.7,
            weight=1.5,
            popup=pop,
        ).add_to(cust_layer)
    cust_layer.add_to(m)

    stn_layer = folium.FeatureGroup(name="Stations", show=True)
    for i in range(d["ns"]):
        r = max(5, min(16, d["s_pow"][i] / 8))
        band = "≤50 kW" if d["s_pow"][i] <= 50 else ">50 kW"
        col = "#27ae60" if d["s_pow"][i] <= 50 else "#f39c12"
        pop = (
            f"<div style='font-family:sans-serif;font-size:13px;line-height:1.6;'>"
            f"<b style='font-size:14px;color:{col};'>Station {d['s_id'][i]}</b><br>"
            f"<table style='border-collapse:collapse;width:100%;'>"
            f"<tr><td style='padding:1px 4px;color:#666;'>Power</td>"
            f"<td style='padding:1px 4px;text-align:right;'><b>{d['s_pow'][i]:.0f} kW</b></td></tr>"
            f"<tr><td style='padding:1px 4px;color:#666;'>Band</td>"
            f"<td style='padding:1px 4px;text-align:right;'>{band}</td></tr>"
            f"<tr><td style='padding:1px 4px;color:#666;'>Connector</td>"
            f"<td style='padding:1px 4px;text-align:right;'>CCS / Type 2</td></tr>"
            f"<tr><td style='padding:1px 4px;color:#666;'>Coords</td>"
            f"<td style='padding:1px 4px;text-align:right;'>{d['s_lat'][i]:.5f}, {d['s_lon'][i]:.5f}</td></tr>"
            f"</table></div>"
        )
        folium.CircleMarker(
            location=(d["s_lat"][i], d["s_lon"][i]),
            radius=r,
            color=col,
            fill=True,
            fill_opacity=0.75,
            weight=1.5,
            popup=pop,
        ).add_to(stn_layer)
    stn_layer.add_to(m)

    folium.Marker(
        [d["d_lat"], d["d_lon"]],
        popup=(
            f"<div style='font-family:sans-serif;font-size:13px;'>"
            f"<b style='color:#e74c3c;font-size:14px;'>Depot</b><br>"
            f"Time window: {d['d_tw_s'] / 3600:.0f}h – {d['d_tw_e'] / 3600:.0f}h<br>"
            f"Coords: {d['d_lat']:.5f}, {d['d_lon']:.5f}</div>"
        ),
        icon=folium.Icon(
            color="red", icon="warehouse", prefix="fa", icon_size=(20, 20)
        ),
    ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


@st.cache_data
def _cached_map_html(d_key):
    d = d_key["data"]
    m = _build_map(d)
    html = m._repr_html_()
    legend = _map_legend_html(d)
    return html.replace("</body>", legend + "</body>")


def _map_legend_html(d):
    return """
    <div style="position:fixed;bottom:24px;left:24px;z-index:9999;
                background:rgba(26,29,35,0.92);color:#e0e0e0;
                padding:12px 16px;border-radius:10px;
                font:13px/1.7 -apple-system,BlinkMacSystemFont,sans-serif;
                box-shadow:0 4px 16px rgba(0,0,0,0.35);
                backdrop-filter:blur(6px);">
      <b style="color:#fff;font-size:14px;">Map legend</b><br>
      <span style="color:#e74c3c;font-size:15px;">&#9679;</span> <b>C</b> Tight TW (&lt;30 min) &nbsp;
      <span style="color:#3498db;font-size:15px;">&#9679;</span> <b>R</b> Medium TW (30m–2h) &nbsp;
      <span style="color:#2ecc71;font-size:15px;">&#9679;</span> <b>RC</b> Wide TW (&gt;2h)<br>
      <span style="color:#27ae60;font-size:14px;">&#9679;</span> <b>Station</b> ≤50 kW (radius ~ power) &nbsp;
      <span style="color:#f39c12;font-size:14px;">&#9679;</span> <b>Station</b> &gt;50 kW<br>
      <span style="color:#ff4444;">&#9632;</span> <b>Depot</b> &nbsp;·&nbsp;
      <span style="color:#aaa;">Circle size ∝ power (kW)</span>
    </div>
    """


def _legend_badges():
    st.markdown(
        """
    <div style="display:flex;gap:20px;flex-wrap:wrap;padding:8px 12px;
                background:#fff;border:1px solid #e1e4e8;border-radius:8px;
                font-size:13px;color:#1a1d23;margin-top:8px;
                box-shadow:0 1px 3px rgba(0,0,0,0.04);">
      <span><b style="color:#e74c3c;">&#9679; C</b> Tight TW (&lt;30 min)</span>
      <span><b style="color:#3498db;">&#9679; R</b> Medium TW (30m–2h)</span>
      <span><b style="color:#2ecc71;">&#9679; RC</b> Wide TW (&gt;2h)</span>
      <span style="color:#d0d7de;">|</span>
      <span><b style="color:#27ae60;">&#9679; Stn</b> ≤50 kW (size ~power)</span>
      <span><b style="color:#f39c12;">&#9679; Stn</b> &gt;50 kW</span>
      <span style="color:#d0d7de;">|</span>
      <span><b style="color:red;">&#9632;</b> Depot</span>
    </div>
    """,
        unsafe_allow_html=True,
    )


@st.cache_data
def _build_terrain_html(elev, d):
    m = folium.Map(
        location=[d["d_lat"], d["d_lon"]],
        zoom_start=12,
        control_scale=True,
        scroll_wheel_zoom=True,
    )
    norm = mcolors.Normalize(vmin=elev.min(), vmax=elev.max())
    cmap = plt.cm.viridis
    for i in range(d["nc"]):
        c = mcolors.to_hex(cmap(norm(elev[1 + i])))
        pop = (
            f"<div style='font-family:sans-serif;font-size:13px;'>"
            f"<b>Customer {d['c_id'][i]}</b><br>"
            f"Elevation: <b>{elev[1 + i]:.0f} m</b><br>"
            f"Coords: {d['c_lat'][i]:.5f}, {d['c_lon'][i]:.5f}</div>"
        )
        folium.CircleMarker(
            location=(d["c_lat"][i], d["c_lon"][i]),
            radius=7,
            color=c,
            fill=True,
            fill_opacity=0.85,
            weight=1.5,
            popup=pop,
        ).add_to(m)
    folium.Marker(
        [d["d_lat"], d["d_lon"]],
        icon=folium.Icon(
            color="red", icon="warehouse", prefix="fa", icon_size=(20, 20)
        ),
        popup=f"<b>Depot</b><br>Elevation: {elev[0]:.0f} m",
    ).add_to(m)
    return m._repr_html_()


# ── tabs ─────────────────────────────────────────────────────────────────


def _tw_class(w):
    if w < 1800:
        return "C (<30 min)", "#e74c3c"
    if w < 7200:
        return "R (30m–2h)", "#3498db"
    return "RC (>2h)", "#2ecc71"


def tab1_map(d):
    html = _cached_map_html({"data": d})
    st.components.v1.html(html, height=720, scrolling=False)
    _legend_badges()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total nodes", f"{1 + d['nc'] + d['ns']:,}")
    c2.metric("Customers", d["nc"])
    c3.metric("Stations", d["ns"])
    c4.metric("Vehicles", 1)
    feas = d["feasibility"]
    status = "passed" if not feas.get("failures") else str(feas["failures"])
    c5.metric("Feasibility", status)


def tab2_data(d):
    sm = d["stn_meta"]
    c1, c2, c3 = st.columns(3)
    c1.metric("OCM stations", f"{sm.get('counts', {}).get('ocm', 0):,}")
    c2.metric("OSM stations", f"{sm.get('counts', {}).get('osm', 0):,}")
    c3.metric("Overlap (merged)", sm.get("overlap", 0))
    st.metric(
        "Power imputed",
        f"{sm.get('imputation_frac', 0) * 100:.1f}% — {sm.get('imputation_rule', '')}",
    )

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        bands = pd.cut(
            d["s_pow"],
            bins=[0, 50, 150, 350],
            labels=["≤50 kW", "51–150 kW", ">150 kW"],
        )
        counts = bands.value_counts().sort_index()
        counts.plot(
            kind="bar", ax=ax, color=["#27ae60", "#f39c12", "#e74c3c"], width=0.7
        )
        ax.set_ylabel("Count")
        ax.set_xlabel("Power band")
        ax.set_title("Stations by power band", fontsize=11)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=0, fontsize=9)
        ax.tick_params(axis="y", labelsize=9)
        plt.tight_layout()
        st.pyplot(fig)
    with c2:
        stns = np.array([d["s_lat"], d["s_lon"]]).T
        dists = np.array(
            [
                np.min(
                    np.linalg.norm(
                        stns - np.array([d["c_lat"][ci], d["c_lon"][ci]]), axis=1
                    )
                )
                * 111_320
                for ci in range(d["nc"])
            ]
        )
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.hist(dists, bins=25, color="#2ecc71", edgecolor="white", alpha=0.85)
        ax.axvline(
            dists.mean(),
            color="#e74c3c",
            ls="--",
            lw=1.5,
            label=f"mean={dists.mean():.0f} m",
        )
        ax.axvline(
            dists.min(),
            color="#f39c12",
            ls=":",
            lw=1.5,
            label=f"min={dists.min():.0f} m",
        )
        ax.set_xlabel("Distance (m)")
        ax.set_ylabel("Customers")
        ax.set_title("Customer → nearest station", fontsize=11)
        ax.legend(fontsize=9)
        ax.tick_params(labelsize=9)
        plt.tight_layout()
        st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(d["s_pow"], bins=25, color="#3498db", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Power (kW)")
    ax.set_ylabel("Count")
    ax.set_title("Station power rating distribution", fontsize=11)
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    st.pyplot(fig)

    cs = d["cust_stats"]
    with st.expander("Instance metadata"):
        st.dataframe(
            pd.DataFrame(
                {
                    "customers fetched": [cs.get("fetched", 0)],
                    "snap rejected": [cs.get("snap_rejected", 0)],
                    "sep rejected": [cs.get("sep_rejected", 0)],
                    "kept": [cs.get("kept", 0)],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )


def tab3_terrain(d):
    elev = d["elev"]
    st.markdown(
        f"**Elevation range:** {elev.min():.1f}–{elev.max():.1f} m "
        f"(Δ={elev.max() - elev.min():.1f} m across {len(elev)} nodes)"
    )

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.hist(elev, bins=25, color="#8e44ad", edgecolor="white", alpha=0.85)
        ax.set_xlabel("Elevation (m)")
        ax.set_ylabel("Nodes")
        ax.set_title("Per-node elevation", fontsize=11)
        ax.axvline(
            elev.mean(),
            color="#e74c3c",
            ls="--",
            lw=1.5,
            label=f"mean={elev.mean():.1f}",
        )
        ax.legend(fontsize=9)
        ax.tick_params(labelsize=9)
        plt.tight_layout()
        st.pyplot(fig)
    with c2:
        if d["ed"] is not None:
            flat = d["ed"][np.triu_indices(len(elev), 1)]
            fig, ax = plt.subplots(figsize=(5.5, 3.2))
            ax.hist(flat, bins=40, color="#e67e22", edgecolor="white", alpha=0.85)
            ax.set_xlabel("Δ elevation (m)")
            ax.set_ylabel("Arcs")
            ax.set_title("Node-to-node elevation deltas", fontsize=11)
            ax.axvline(
                flat.mean(),
                color="#e74c3c",
                ls="--",
                lw=1.5,
                label=f"mean={flat.mean():.1f}",
            )
            ax.legend(fontsize=9)
            ax.tick_params(labelsize=9)
            plt.tight_layout()
            st.pyplot(fig)

    st.components.v1.html(_build_terrain_html(elev, d), height=500, scrolling=False)

    st.markdown(
        """
    <div style="display:flex;gap:10px;align-items:center;padding:6px 12px;
                background:#fff;border:1px solid #e1e4e8;border-radius:8px;
                font-size:12px;color:#1a1d23;margin-top:6px;">
      <b>Elevation (m):</b>
      <span style="display:inline-block;width:22px;height:10px;background:#440154;border-radius:2px;"></span> 872
      <span style="display:inline-block;width:22px;height:10px;background:#3b528b;border-radius:2px;"></span>
      <span style="display:inline-block;width:22px;height:10px;background:#21918c;border-radius:2px;"></span>
      <span style="display:inline-block;width:22px;height:10px;background:#5ec962;border-radius:2px;"></span>
      <span style="display:inline-block;width:22px;height:10px;background:#fde725;border-radius:2px;"></span> 920
      <span style="color:#656d76;">viridis · 281 nodes · node_delta mode</span>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.info(
        "**Terrain fix:** the DEM tile-to-geoTIFF conversion was georeferencing every tile "
        "**one degree south** (lat/lon axes swapped). That produced ~615 m for the Bengaluru "
        "depot instead of the correct ~914 m. The guard in `src/evrp/data/elevation.py` "
        "now asserts each tile's bounds match its SRTM filename convention "
        "(`N<lat>E<lon>` = `[lon,lon+1]×[lat,lat+1]`), failing loudly if a tile is mislabelled."
    )


def tab4_charging(d):
    st.subheader("Demo route charging schedule")
    route = d["route"]
    st.caption(
        f"{len(route['node_indices'])} stops · "
        f"total arc energy {route['arc_energy'].sum():.1f} kWh"
    )

    c1, c2, c3, c4 = st.columns(4)
    soc_init = c1.slider(
        "Initial SoC",
        0.10,
        0.90,
        float(d["v_si"]),
        0.05,
        help="SoC fraction at route start",
    )
    stn_power = c2.slider("Station power (kW)", 7.4, 150.0, 50.0, 0.1)
    price = c3.slider("Energy price (INR/kWh)", 2.0, 20.0, 7.0, 0.5)
    tw_tight = c4.slider(
        "Time-window tightness",
        0.2,
        1.0,
        1.0,
        0.1,
        help="1.0 = full width, 0.2 = narrow windows",
    )

    model = st.radio(
        "Charging model",
        ["Linear (constant power)", "CC-CV (SOS2)"],
        horizontal=True,
        help="CC-CV captures the slow CV taper tail",
    )
    model_key = "pwl" if "CC-CV" in model else "linear"

    c_a, c_b = st.columns([1, 5])
    with c_a:
        preset = st.button(
            "Energy-infeasible preset", help="2.5x arc energy to force elastic slack"
        )
        solve = st.button("Solve", type="primary", use_container_width=True)

    ae = route["arc_energy"]
    if preset:
        ae = ae * 2.5

    vehicle = VehicleSpec(
        capacity_kwh=d["v_cap"],
        soc_min_frac=d["v_smin"],
        soc_max_frac=d["v_smax"],
        soc_init_frac=soc_init,
        soc_end_frac=d["v_se"],
        payload_max_kg=d["v_pl"],
    )
    lp_nodes = _lp_nodes(d, route, stn_power, price, tw_tight)

    if solve or preset:
        t0 = time.perf_counter()
        fn = solve_charging_pwl if model_key == "pwl" else solve_charging_lp
        res = fn(lp_nodes, ae, route["arc_time"], vehicle, start_time=d["d_tw_s"])
        elapsed = (time.perf_counter() - t0) * 1000

        s1, s2, s3 = st.columns(3)
        s1.metric("Solve time", f"{elapsed:.1f} ms")
        s2.metric("Status", res.status)
        s3.metric(
            "Feasible",
            str(res.feasible),
            delta="elastic slack"
            if not res.feasible and res.soc_shortfall.sum() > 0
            else None,
        )

        tbl = pd.DataFrame(
            {
                "Node": [n.name for n in lp_nodes],
                "arrival SoC (kWh)": [
                    f"{res.soc_arrival[i]:.2f}" for i in range(len(lp_nodes))
                ],
                "kWh bought": [
                    f"{max(0, res.energy_purchased[i]):.2f}"
                    for i in range(len(lp_nodes))
                ],
                "charge (min)": [
                    f"{res.charge_duration[i] / 60:.1f}" for i in range(len(lp_nodes))
                ],
                "start (h)": [
                    f"{res.service_start[i] / 3600:.2f}" for i in range(len(lp_nodes))
                ],
                "shadow price": [
                    f"{res.lambda_soc[i]:.1f}" for i in range(len(lp_nodes))
                ],
                "lateness (s)": [
                    f"{res.lateness[i]:.1f}" for i in range(len(lp_nodes))
                ],
                "SoC shortfall": [
                    f"{res.soc_shortfall[i]:.3f}" for i in range(len(lp_nodes))
                ],
            }
        )
        st.dataframe(tbl, use_container_width=True, hide_index=True, height=220)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
        times = res.service_start / _H
        soc = res.soc_arrival
        ax1.plot(times, soc, "o-", color="#2980b9", lw=2.5, ms=7, mfc="white", mew=2)
        ax1.axhline(
            vehicle.soc_min,
            color="#e74c3c",
            ls="--",
            lw=1.5,
            label=f"SoC floor = {vehicle.soc_min:.1f} kWh",
        )
        ax1.axhline(
            vehicle.soc_end,
            color="#f39c12",
            ls=":",
            lw=1.5,
            label=f"end reserve = {vehicle.soc_end:.1f} kWh",
        )
        for i, n in enumerate(lp_nodes):
            if n.is_station and res.charge_duration[i] > 1:
                ax1.annotate(
                    f"+{res.energy_purchased[i]:.1f} kWh\n({res.charge_duration[i] / 60:.0f} min)",
                    xy=(times[i], soc[i]),
                    xytext=(times[i] + 0.15, soc[i] - 2.5),
                    arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.5),
                    fontsize=8,
                    color="#27ae60",
                    fontweight="bold",
                )
        ax1.set_xlabel("Time (h)", fontsize=10)
        ax1.set_ylabel("SoC (kWh)", fontsize=10)
        ax1.set_title("SoC trajectory", fontsize=11, fontweight="bold")
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.2)
        ax1.tick_params(labelsize=9)

        cb = _cost_breakdown(res, lp_nodes)
        labels, vals, cols = zip(
            *[
                ("Energy", cb["energy_cost"], "#27ae60"),
                ("Degradation", cb["deg"], "#e67e22"),
                ("Time", cb["time_c"], "#3498db"),
                ("Late penalty", cb["late_p"], "#e74c3c"),
                ("SoC penalty", cb["soc_p"], "#9b59b6"),
            ]
        )
        bars = ax2.barh(list(labels), list(vals), color=list(cols), height=0.55)
        ax2.set_xlabel("Cost (INR)", fontsize=10)
        ax2.set_title(
            f"Cost breakdown — total {cb['total']:.1f} INR",
            fontsize=11,
            fontweight="bold",
        )
        for bar, val in zip(bars, vals):
            if val > 0:
                ax2.text(
                    bar.get_width() + max(vals) * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}",
                    va="center",
                    fontsize=9,
                )
        ax2.tick_params(labelsize=9)
        plt.tight_layout()
        st.pyplot(fig)


def _cost_breakdown(res, nodes):
    w = CostWeights()
    ekwh = sum(
        max(0.0, res.energy_purchased[i]) for i, n in enumerate(nodes) if n.is_station
    )
    ecost = sum(
        res.energy_purchased[i] * nodes[i].price
        for i, n in enumerate(nodes)
        if n.is_station
    )
    return dict(
        energy_kwh=ekwh,
        energy_cost=ecost,
        deg=ekwh * w.degradation,
        time_c=w.time * res.service_start[-1],
        late_p=w.penalty_late * res.lateness.sum(),
        soc_p=w.penalty_soc * res.soc_shortfall.sum(),
        total=res.cost,
        true=res.true_cost,
    )


def tab5_energy(d):
    physics = PhysicsModel()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    grades = np.linspace(-0.06, 0.06, 50)
    masses = [d["v_pl"], 300.0, 0.0]
    labels = [f"{d['v_pl']:.0f} kg (max)", "300 kg", "0 kg (empty)"]
    colors = ["#e74c3c", "#3498db", "#2ecc71"]
    base_dist = 5000.0
    base_speed = 450.0
    for mass, lab, col in zip(masses, labels, colors):
        vals = [
            physics.arc_energy(
                Arc(0, 1, base_dist, base_speed, g * base_dist), mass, 22.0
            )
            / (base_dist / 1000.0)
            for g in grades
        ]
        axes[0].plot(grades * 100, vals, label=lab, color=col, lw=2.5)
    axes[0].axhline(
        0.15, color="gray", ls="--", lw=2, label="0.15 kWh/km (lit.)", alpha=0.7
    )
    axes[0].set_xlabel("Road gradient (%)", fontsize=10)
    axes[0].set_ylabel("kWh/km", fontsize=10)
    axes[0].set_title("Energy vs gradient", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.15)
    axes[0].tick_params(labelsize=9)

    temps = np.linspace(5, 40, 50)
    for mass, lab, col in zip(masses, labels, colors):
        vals = [
            physics.arc_energy(Arc(0, 1, base_dist, base_speed, 0.0), mass, t)
            / (base_dist / 1000.0)
            for t in temps
        ]
        axes[1].plot(temps, vals, label=lab, color=col, lw=2.5)
    axes[1].axhline(
        0.15, color="gray", ls="--", lw=2, label="0.15 kWh/km (lit.)", alpha=0.7
    )
    axes[1].set_xlabel("Ambient temperature (°C)", fontsize=10)
    axes[1].set_ylabel("kWh/km", fontsize=10)
    axes[1].set_title("Energy vs temperature", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.15)
    axes[1].tick_params(labelsize=9)

    plt.tight_layout()
    st.pyplot(fig)

    st.caption(
        "Physics model includes rolling resistance, aerodynamic drag, gradient grade, "
        "regenerative braking (capped at 40 kW), and HVAC load. "
        "Calibrate the flat rate before comparing."
    )


# ── CSS ──────────────────────────────────────────────────────────────────


def _inject_css():
    st.markdown(
        """
    <style>
    .stApp { background: #f8f9fa; }

    #MainMenu, footer, header { visibility: hidden; }

    [data-testid="stSidebar"] {
        background: #1a1d23;
        border-right: 1px solid #2d3139;
    }
    [data-testid="stSidebar"] * { color: #c9d1d9 !important; }
    [data-testid="stSidebar"] label { color: #c9d1d9 !important; }
    [data-testid="stSidebar"] .stSelectbox > div > div {
        background: #21262c !important;
        border: 1px solid #30363d !important;
    }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] {
        color: #58a6ff !important;
    }

    [data-testid="stMetric"] {
        background: #fff;
        border: 1px solid #e1e4e8;
        border-radius: 8px;
        padding: 8px 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    [data-testid="stMetricValue"] { color: #1a1d23 !important; font-weight: 600; }
    [data-testid="stMetricLabel"] { color: #656d76 !important; font-size: 12px; }

    [data-testid="stTabs"] [data-testid="stTab"] {
        font-size: 14px; font-weight: 500;
    }

    .map-container iframe {
        border-radius: 8px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    }

    h1 { font-size: 1.5rem !important; font-weight: 700 !important; color: #1a1d23 !important; }
    h2 { font-size: 1.15rem !important; font-weight: 600 !important; color: #1a1d23 !important; }
    h3 { font-size: 1rem !important; font-weight: 600 !important; }
    </style>
    """,
        unsafe_allow_html=True,
    )


# ── main ─────────────────────────────────────────────────────────────────


def main():
    st.set_page_config(
        page_title="EVRP-Dynamic Viewer",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()

    st.markdown(
        """
    <div style="display:flex;align-items:center;gap:12px;margin-bottom:6px;">
      <span style="font-size:28px;">&#x26A1;</span>
      <h1 style="margin:0;">EVRP-Dynamic Viewer</h1>
    </div>
    <p style="color:#656d76;margin:0 0 18px 4px;font-size:14px;">
      Dynamic EV Routing Problem · Time Windows · Partial Recharging · Memetic GA
    </p>
    """,
        unsafe_allow_html=True,
    )

    path = _pick_instance()
    d = load_prepared(path)

    with st.sidebar:
        st.markdown("### Instance")
        st.markdown(f"**{d['name']}** · seed {d['seed']}")
        st.markdown(f"Built: `{d['built_on']}`")
        st.markdown("---")
        st.markdown("**Data pipeline**")
        st.caption(f"Routing: `{d['routing']}` · Elevation: `{d['elev_mode']}`")
        st.caption(f"BBox: `{d['bbox'].get('name', '?')}`")
        feas = d["feasibility"]
        status = "passed" if not feas.get("failures") else str(feas["failures"])
        st.markdown(f"**Feasibility:** {status}")
        if feas.get("mean_dist_to_station_m"):
            st.caption(f"Mean dist→station: {feas['mean_dist_to_station_m']:.0f} m")
            st.caption(f"Min dist→station: {feas['min_dist_to_station_m']:.0f} m")

        st.markdown("---")
        st.markdown("**Vehicle**")
        st.caption(f"Battery: {d['v_cap']:.0f} kWh · Payload max: {d['v_pl']:.0f} kg")
        st.caption(
            f"SoC range: {d['v_smin']:.0%}–{d['v_smax']:.0%} · Init: {d['v_si']:.0%}"
        )

        st.markdown("---")
        st.markdown("**Abbreviations**")
        st.caption("""
        **SoC** State of Charge · **TW** Time Window
        C = tight (<30 min) · R = medium (30m–2h) · RC = wide (>2h)
        **CC-CV** Constant Current–Constant Voltage charging
        **SOS2** Special Ordered Set type 2 (MILP)
        **OCM** Open Charge Map · **OSM** OpenStreetMap
        **OSRM** Open Source Routing Machine
        **DEM** Digital Elevation Model (SRTM)
        **HVAC** Heating, Ventilation, Air Conditioning
        **LP** Linear Program · **MILP** Mixed-Integer LP
        **GA** Genetic Algorithm · **ToU** Time-of-Use pricing
        **kWh** kilowatt-hour · **kW** kilowatt
        """)

    t1, t2, t3, t4, t5 = st.tabs(
        [
            "Map",
            "Data sources",
            "Terrain",
            "Charging LP",
            "Energy model",
        ]
    )
    with t1:
        tab1_map(d)
    with t2:
        tab2_data(d)
    with t3:
        tab3_terrain(d)
    with t4:
        tab4_charging(d)
    with t5:
        tab5_energy(d)


if __name__ == "__main__":
    main()
