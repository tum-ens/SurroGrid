"""OpenDHW hot-water profiles follow the calendar of the profile year (no database)."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd

from gridexpand.allocation.config import config
from gridexpand.allocation.functions.infdb_ro_heat import generate_opendhw
from gridexpand.common.timeframe import REFERENCE_YEAR


def test_off_day_pattern_falls_on_weekends_of_the_profile_year():
    building = pd.DataFrame({
        "objectid": ["a"], "bus": [0], "building_type": ["MFH"], "occ_list": [[3] * 12],
    })
    daily = generate_opendhw(building, base_seed=7)[(0, "water_heat")].to_numpy().reshape(365, 24)

    # OpenDHW's off-day profile puts its peak at 07:00-09:00, the work-day profile at 06:30-07:30,
    # so the share of the day in the 08 h hour tells the two apart (about 19 % against 1 %).
    share_08h = daily[:, 8] / daily.sum(axis=1)

    days = pd.date_range(f"{REFERENCE_YEAR}-01-01", periods=365)
    holiday = np.isin(np.arange(1, 366), config.HOLIDAYS)
    weekend = days.dayofweek >= 5
    assert datetime.date(REFERENCE_YEAR, 1, 1).weekday() == 3  # the year starts on a Thursday
    assert share_08h[weekend & ~holiday].mean() > 0.15
    assert share_08h[~weekend & ~holiday].mean() < 0.06
