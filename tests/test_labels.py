"""Labels: the seed's capacity, the EPA nameplate, the local-standard-time hour, and CF."""

import numpy as np
import pandas as pd

from sat2emissions.labels import (
    UTC_OFFSET_STANDARD,
    capacity_factor,
    capacity_sum_distinct,
    local_standard_hour,
    nameplate_from_attributes,
)


def test_capacity_sum_distinct_double_counts_a_plant_that_changed_size():
    # A plant listed at 660 MW, then 1,980 MW after an expansion: the seed's rule adds both.
    assert capacity_sum_distinct([660, 660, 1980]) == 2640
    assert capacity_sum_distinct([1300]) == 1300


def test_nameplate_sums_bracketed_generators_for_the_earliest_year():
    a = pd.DataFrame(
        {
            "Facility ID": [1, 1, 1, 2],
            "Year": [2019, 2019, 2020, 2019],
            "Associated Generators & Nameplate Capacity (MWe)": [
                "1 (714.6), 1A (12.0)",
                "2 (700)",
                "1 (999)",
                None,
            ],
        }
    )
    np.testing.assert_allclose(nameplate_from_attributes(a).loc[[1, 2]].to_numpy(), [1426.6, 0.0])
    assert nameplate_from_attributes(a, year=2020).loc[1] == 999


def test_local_standard_hour_ignores_daylight_saving():
    ts = pd.Series(pd.to_datetime(["2019-07-01 16:10", "2019-01-01 03:30"], utc=True))
    day, hour = local_standard_hour(ts, pd.Series([-5, -5]))
    # July in Pennsylvania is EDT on the clock, but CAMPD hours stay EST: 11, not 12.
    assert hour.tolist() == [11, 22]
    assert day.tolist() == ["2019-07-01", "2018-12-31"]


def test_offsets_cover_the_sixteen_plants_in_two_zones():
    assert len(UTC_OFFSET_STANDARD) == 16
    assert set(UTC_OFFSET_STANDARD.values()) == {-5, -6}


def test_capacity_factor_is_clipped():
    np.testing.assert_allclose(capacity_factor([0, 500, 2000, -5], 1000), [0, 0.5, 1, 0])
