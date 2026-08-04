"""Folium map of an Instance — depot, customers, stations.

Station markers sized by power_kw.  Saved to HTML.
"""

from __future__ import annotations

import logging
from pathlib import Path

from evrp.domain.entities import Instance

logger = logging.getLogger(__name__)


def render_map(instance: Instance, output_path: str | Path) -> Path:
    """Render an instance to a folium HTML map.

    Parameters
    ----------
    instance : Instance
    output_path : str | Path
        Output HTML file path.

    Returns
    -------
    Path
        Absolute path to the HTML file.
    """
    try:
        import folium
        from folium.plugins import MarkerCluster
    except ImportError as exc:
        raise ImportError(
            "Map rendering requires the viz extra. "
            "Install with: pip install -e '.[viz]'"
        ) from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    depot_coords = (instance.depot.coords.lat, instance.depot.coords.lon)
    m = folium.Map(location=depot_coords, zoom_start=12, control_scale=True)

    # Depot.
    folium.Marker(
        depot_coords,
        popup=(
            f"Depot (TW: {instance.depot.tw_start_s:.0f}s"
            f"–{instance.depot.tw_end_s:.0f}s)"
        ),
        icon=folium.Icon(color="red", icon="warehouse", prefix="fa"),
    ).add_to(m)

    # Customers.
    for c in instance.customers:
        folium.CircleMarker(
            location=(c.coords.lat, c.coords.lon),
            radius=5,
            color="blue",
            fill=True,
            fill_opacity=0.6,
            popup=f"Customer {c.id}: demand={c.demand_kg:.0f}kg, "
            f"TW={c.tw_start:.0f}–{c.tw_end:.0f}s",
        ).add_to(m)

    # Stations — clustered for cleanliness.
    station_cluster = MarkerCluster(
        options={"maxClusterRadius": 40, "disableClusteringAtZoom": 14}
    ).add_to(m)
    for s in instance.stations:
        radius = max(6, min(20, s.power_kw / 5))
        folium.CircleMarker(
            location=(s.coords.lat, s.coords.lon),
            radius=radius,
            color="green",
            fill=True,
            fill_opacity=0.7,
            popup=f"Station {s.id}: {s.power_kw:.0f} kW",
        ).add_to(station_cluster)

    m.save(str(output_path))
    logger.info("Map saved to %s", output_path)
    return output_path.resolve()
