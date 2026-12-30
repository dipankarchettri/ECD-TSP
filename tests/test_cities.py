"""Instances of further cities from a local map extract, and their variants."""

from __future__ import annotations

import dataclasses
import shutil
import subprocess

import numpy as np
import pytest

from evrp.data.benchmark import parse_schneider
from evrp.data.osm_extract import CHARGERS, SHOPS, read_nodes
from evrp.domain.entities import Instance
from scripts.make_variant import make_variant

OSM = """<?xml version="1.0"?><osm version="0.6">
<node id="3" lat="13.1" lon="80.1"><tag k="amenity" v="cafe"/></node>
<node id="5" lat="13.2" lon="80.2"><tag k="amenity" v="charging_station"/></node>
<node id="6" lat="13.3" lon="80.3"><tag k="amenity" v="school"/></node>
<node id="7" lat="13.0" lon="80.0"><tag k="shop" v="bakery"/></node>
</osm>"""


@pytest.mark.skipif(shutil.which("osmium") is None, reason="needs osmium-tool")
def test_reads_the_wanted_nodes_in_order(tmp_path):
    (tmp_path / "a.osm").write_text(OSM)
    extract = tmp_path / "a.osm.pbf"
    subprocess.run(
        ["osmium", "cat", str(tmp_path / "a.osm"), "-o", str(extract)], check=True,
        timeout=30)
    shops = read_nodes(extract, SHOPS)
    assert [(e["id"], e["lat"], e["lon"]) for e in shops] == [
        (3, 13.1, 80.1), (7, 13.0, 80.0)]
    assert shops[1]["tags"]["shop"] == "bakery"
    assert [e["id"] for e in read_nodes(extract, CHARGERS)] == [5]


def test_a_missing_extract_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_nodes(tmp_path / "none.osm.pbf", SHOPS)


def test_variants_change_what_they_say_and_nothing_else(tmp_path):
    inst = parse_schneider("data/instances/benchmark/schneider/c101C5.txt")
    inst = dataclasses.replace(inst, elevation_m=np.zeros(len(inst.distance_m)))
    base = tmp_path / "base.json"
    inst.to_json(base)
    path = make_variant(base, "small_wide", capacity_kwh=5.0, window_factor=2.0)
    new = Instance.from_json(path)
    assert {v.capacity_kwh for v in new.vehicles} == {5.0}
    assert new.metadata["variant"] == {"capacity_kwh": 5.0, "window_factor": 2.0}
    assert (new.distance_m == inst.distance_m).all()
    assert new.stations == inst.stations
    for old, c in zip(inst.customers, new.customers, strict=True):
        assert (c.tw_start, c.demand_kg) == (old.tw_start, old.demand_kg)
        assert c.tw_end == pytest.approx(min(
            old.tw_start + 2 * (old.tw_end - old.tw_start), inst.depot.tw_end_s))
    with pytest.raises(FileExistsError):
        make_variant(base, "small_wide", capacity_kwh=5.0)
    with pytest.raises(ValueError):
        make_variant(base, "same")
