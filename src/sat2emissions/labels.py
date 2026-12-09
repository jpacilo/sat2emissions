"""Ground truth: on/off labels, capacity, and the capacity factor at the moment of a sounding.

The capacity factor (CF) of a plant at hour ``h`` is its gross output over its nameplate
capacity, ``CF_h = P_h / C``, clipped to [0, 1]. Two things decide whether that number is
right: which capacity ``C`` is used, and which hour ``h`` of the metered record is matched
to the satellite overpass. This module does both the way the seed did (to reproduce its
labels) and the corrected way.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# CAMPD reports operating hours in each facility's local standard time (no daylight saving).
# Standard UTC offsets of the 16 US plants (EPA facility id -> hours). Rockport (6166) is in
# Spencer County, Indiana, which keeps Central time; Alabama and Arkansas are Central too.
UTC_OFFSET_STANDARD = {
    136: -5,  # Seminole, FL
    703: -5,  # Bowen, GA
    2832: -5,  # Miami Fort, OH
    3118: -5,  # Conemaugh, PA
    3122: -5,  # Homer City, PA
    3136: -5,  # Keystone, PA
    3149: -5,  # Montour, PA
    3935: -5,  # John E Amos, WV
    3948: -5,  # Mitchell, WV
    6002: -6,  # James H Miller Jr, AL
    6009: -6,  # White Bluff, AR
    6166: -6,  # Rockport, IN
    6257: -5,  # Scherer, GA
    6264: -5,  # Mountaineer, WV
    6641: -6,  # Independence, AR
    8102: -5,  # Gen J M Gavin, OH
}


def capacity_sum_distinct(capacity_values) -> float:
    """The seed's capacity: the sum of the *distinct* values in Climate TRACE's capacity list.

    The list holds the plant's capacity in successive periods (a plant that grew from 660 to
    1,980 MW lists both), so adding them up overstates capacity whenever it ever changed.
    """
    return float(np.sum(np.unique(np.asarray(capacity_values, dtype=float))))


_NAMEPLATE = re.compile(r"\(([\d.]+)\)")


def nameplate_from_attributes(attributes: pd.DataFrame, year: int | None = None) -> pd.Series:
    """Facility nameplate capacity (MW) from CAMPD unit attributes.

    Each unit row lists its generators as ``"1 (714.6), 1A (12.0)"``; summing the bracketed
    values over the facility's units gives the facility's nameplate. ``year`` picks one
    reporting year (default: the earliest available, the closest to the 2017-2020 study).
    """
    a = attributes.copy()
    yr = year if year is not None else int(a["Year"].min())
    a = a[a["Year"] == yr]
    col = "Associated Generators & Nameplate Capacity (MWe)"
    a["mw"] = a[col].map(lambda s: sum(float(x) for x in _NAMEPLATE.findall(str(s))) if pd.notna(s) else 0.0)
    return a.groupby("Facility ID")["mw"].sum().rename("nameplate_mw")


def local_standard_hour(ts_utc: pd.Series, offset_hours: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(date string, hour) of a UTC timestamp in a fixed-offset local standard time."""
    local = ts_utc.dt.tz_convert("UTC").dt.tz_localize(None) + pd.to_timedelta(offset_hours, unit="h")
    return local.dt.strftime("%Y-%m-%d"), local.dt.hour


def capacity_factor(gross_load_mw, capacity_mw) -> np.ndarray:
    """Hourly CF = gross load / capacity, clipped to [0, 1] as in the seed."""
    return np.clip(np.asarray(gross_load_mw, float) / np.asarray(capacity_mw, float), 0.0, 1.0)
