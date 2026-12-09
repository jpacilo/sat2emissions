"""The static site: its data agree with the pipeline, and its prose agrees with its data."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site" / "data"
RESULTS = ROOT / "results"

needs_site = pytest.mark.skipif(
    not (SITE / "summary.json").exists(), reason="run scripts/08_export_site.py first"
)


def load(name):
    return json.loads((SITE / f"{name}.json").read_text())


@needs_site
def test_every_quoted_number_matches_the_data():
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "site_claims.py"), "--check"], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout + r.stderr


@needs_site
def test_site_stays_small():
    total = sum(f.stat().st_size for f in SITE.iterdir() if f.is_file())
    assert total < 3 * 1024**2


@needs_site
def test_site_data_agree_with_results():
    s, ev = load("summary"), load("eval")
    for k in ("labels", "stage1", "stage2", "emissions"):
        r = json.loads((RESULTS / f"{k}.json").read_text())
        if k == "stage1":
            r.pop("per_plant_retrained", None)  # dropped by 08_export_site.py to keep the page small
        assert s[k] == r
    assert ev["n"] == s["stage1"]["n_test_soundings"]
    assert len(ev["logged"]["y"]) == s["stage1"]["as_logged"]["rows"]


@needs_site
def test_gallery_matches_its_atlases():
    from PIL import Image

    g = load("gallery")
    for half in ("rgb", "nss"):
        w, h = Image.open(SITE / f"gallery_{half}.webp").size
        assert w == g["cols"] * g["px"] and h >= -(-g["n"] // g["cols"]) * g["px"]
    assert len(g["box"]) == g["n"] and all(len(b) == 4 for b in g["box"])


@needs_site
def test_plants_and_towers_are_consistent():
    p, lab = load("plants"), load("summary")["labels"]
    assert len(p["key"]) == p["n"] == lab["n_plants"]  # 16 US + 21 European plants + 17 unmatched towers
    assert sum(k.startswith(("US-", "CT-")) for k in p["key"]) == 37
    assert len(p["towers"]["id"]) == lab["n_towers"]
    assert max(p["towers"]["plant"]) < p["n"]
