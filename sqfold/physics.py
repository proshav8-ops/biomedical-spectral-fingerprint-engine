"""Needle hydraulics for the hub pressure sensor.

The hub reading is tissue pressure plus the drop along the needle. At a
therapy rate that drop hides the tissue on a fine needle, so the controller
subtracts it and refuses gauges where the subtraction would dominate.
"""

from __future__ import annotations

import math
from enum import Enum

# Regular-wall internal diameters, millimetres.
GAUGE_ID_MM = {18: 0.838, 20: 0.603, 22: 0.413, 25: 0.260}
NEEDLE_LENGTH_MM = 25.0
# Gauges whose therapy-rate drop is still small enough to subtract.
USABLE_GAUGES = (18, 20, 22)

# Water dynamic viscosity, mPa·s. Standard values, used only for the drop.
_VISCOSITY_MPA_S = (
    (5.0, 1.519),
    (10.0, 1.307),
    (15.0, 1.138),
    (20.0, 1.002),
    (25.0, 0.890),
    (30.0, 0.798),
    (37.0, 0.692),
    (40.0, 0.653),
)


class Tissue(Enum):
    """Class from the bipolar tip. The ohm map is not in this iteration."""

    UNKNOWN = "unknown"
    DERMIS = "dermis"
    SUBCUTIS = "subcutis"
    MUSCLE = "muscle"
    SHORTED = "shorted"
    AMBIGUOUS = "ambiguous"


def viscosity_mpa_s(temp_c: float) -> float:
    points = _VISCOSITY_MPA_S
    if temp_c <= points[0][0]:
        return points[0][1]
    if temp_c >= points[-1][0]:
        return points[-1][1]
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t0 <= temp_c <= t1:
            span = t1 - t0
            return v0 + (v1 - v0) * ((temp_c - t0) / span)
    return points[-1][1]


def needle_drop_mmhg(gauge: int, rate_ml_min: float, temp_c: float) -> float:
    """Hagen–Poiseuille drop from hub to tip, in mmHg."""
    if rate_ml_min <= 0:
        return 0.0
    if gauge not in GAUGE_ID_MM:
        raise ValueError(f"unknown gauge {gauge}")
    radius_m = (GAUGE_ID_MM[gauge] / 2.0) / 1000.0
    length_m = NEEDLE_LENGTH_MM / 1000.0
    flow_m3_s = (rate_ml_min * 1e-6) / 60.0
    eta = viscosity_mpa_s(temp_c) * 1e-3
    drop_pa = (8.0 * eta * length_m * flow_m3_s) / (math.pi * radius_m**4)
    return drop_pa / 133.322


def tissue_pressure_mmhg(
    hub_mmhg: float, gauge: int, rate_ml_min: float, temp_c: float
) -> float:
    return hub_mmhg - needle_drop_mmhg(gauge, rate_ml_min, temp_c)
