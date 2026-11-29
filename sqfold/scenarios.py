"""Scripted sensor traces. The controller, not this file, decides the valve."""

from __future__ import annotations

from sqfold.controller import PUNCTURE_TIMEOUT_MIN, Order, Sample, Set
from sqfold.physics import Tissue, needle_drop_mmhg

TEMP_C = 22.0


def hub_for(tissue_mmhg: float, gauge: int, rate_ml_min: float, temp_c: float = TEMP_C) -> float:
    return tissue_mmhg + needle_drop_mmhg(gauge, rate_ml_min, temp_c)


def sample(
    *,
    fold_mm: float = 16.0,
    punctured: bool = False,
    tissue_mmhg: float = 0.0,
    gauge: int = 20,
    rate_ml_min: float = 1.0,
    pad_wet: bool = False,
    tissue: Tissue = Tissue.UNKNOWN,
    fluid_temp_c: float = TEMP_C,
    pad_on_skin: bool = True,
    jaws_holding: bool = True,
    hub_pressure_mmhg: float | None = None,
) -> Sample:
    hub = (
        hub_for(tissue_mmhg, gauge, rate_ml_min, fluid_temp_c)
        if hub_pressure_mmhg is None
        else hub_pressure_mmhg
    )
    return Sample(
        fold_mm=fold_mm,
        punctured=punctured,
        hub_pressure_mmhg=hub,
        pad_wet=pad_wet,
        tissue=tissue,
        fluid_temp_c=fluid_temp_c,
        pad_on_skin=pad_on_skin,
        jaws_holding=jaws_holding,
    )


def _order(gauge: int = 20, volume_ml: float = 24.0) -> Order:
    return Order(volume_ml=volume_ml, therapy_rate_ml_min=12.0, gauge=gauge, max_stroke_mm=10.0)


def _play(order: Order, frames: list[tuple[Sample, float, str]]) -> list[dict]:
    device = Set(order)
    trace = []
    for reading, dt_min, note in frames:
        status = device.tick(reading, dt_min).as_dict()
        status["note"] = note
        trace.append(status)
    return trace


def _good(gauge: int, tissue: Tissue = Tissue.SUBCUTIS, tissue_mmhg: float = 25.0) -> Sample:
    return sample(
        gauge=gauge,
        punctured=True,
        tissue=tissue,
        tissue_mmhg=tissue_mmhg,
        rate_ml_min=1.0,
    )


def _running(gauge: int, tissue_mmhg: float = 25.0, **overrides) -> Sample:
    return sample(
        gauge=gauge,
        punctured=True,
        tissue=Tissue.MUSCLE,
        tissue_mmhg=tissue_mmhg,
        rate_ml_min=12.0,
        **overrides,
    )


def scenario_good_cat() -> list[dict]:
    gauge = 20
    order = _order(gauge)
    placed = sample(gauge=gauge, punctured=False, tissue=Tissue.UNKNOWN)
    return _play(
        order,
        [
            (placed, 0.0, "Pad on a 16 mm fold"),
            (_good(gauge), 0.0, "Puncture and slow pressure test"),
            (_running(gauge), 1.0, "First minute, tip class deliberately wrong"),
            (_running(gauge), 1.0, "Second minute reaches the locked 24 mL"),
        ],
    )


def scenario_through_and_through() -> list[dict]:
    gauge = 20
    return _play(
        _order(gauge),
        [
            (sample(gauge=gauge), 0.0, "Fold accepted"),
            (
                _good(gauge, tissue_mmhg=0.0, tissue=Tissue.AMBIGUOUS),
                0.0,
                "Tip in open air, pressure at the needle drop only",
            ),
        ],
    )


def scenario_thin_fold() -> list[dict]:
    return _play(
        _order(),
        [
            (sample(fold_mm=8.0), 0.0, "8 mm fold, margin would leave a 2 mm stroke"),
            (sample(fold_mm=16.0), 0.0, "Same set, moved to a taller fold"),
        ],
    )


def scenario_intradermal() -> list[dict]:
    gauge = 20
    return _play(
        _order(gauge),
        [
            (sample(gauge=gauge), 0.0, "Fold accepted"),
            (
                _good(gauge, tissue=Tissue.DERMIS, tissue_mmhg=180.0),
                0.0,
                "High test pressure in skin",
            ),
        ],
    )


def scenario_muscle_overlap() -> list[dict]:
    """Pressure sits in the window. The tip class is what keeps the valve shut."""
    gauge = 20
    return _play(
        _order(gauge),
        [
            (sample(gauge=gauge), 0.0, "Fold accepted"),
            (
                _good(gauge, tissue=Tissue.MUSCLE, tissue_mmhg=30.0),
                0.0,
                "Muscle with a harmless-looking pressure",
            ),
        ],
    )


def scenario_cold_bag() -> list[dict]:
    return _play(
        _order(),
        [
            (sample(fluid_temp_c=6.0), 0.0, "Bag still at refrigerator temperature"),
            (sample(fluid_temp_c=22.0), 0.0, "Same set after the bag warms"),
        ],
    )


def scenario_fur() -> list[dict]:
    return _play(
        _order(),
        [
            (sample(fold_mm=14.0, punctured=False), 0.0, "Jaws close on a thick coat"),
            (
                sample(fold_mm=14.0, punctured=False),
                PUNCTURE_TIMEOUT_MIN,
                "No puncture release before the timeout",
            ),
        ],
    )


def scenario_shift() -> list[dict]:
    gauge = 20
    return _play(
        _order(gauge, volume_ml=48.0),
        [
            (sample(gauge=gauge), 0.0, "Fold accepted"),
            (_good(gauge), 0.0, "Confirmed"),
            (_running(gauge), 0.5, "6 mL delivered"),
            (
                _running(gauge, pad_on_skin=False, jaws_holding=False),
                0.1,
                "Animal moves, fold lost",
            ),
        ],
    )


def scenario_leak() -> list[dict]:
    gauge = 20
    return _play(
        _order(gauge, volume_ml=48.0),
        [
            (sample(gauge=gauge), 0.0, "Fold accepted"),
            (_good(gauge), 0.0, "Confirmed"),
            (_running(gauge), 0.25, "3 mL delivered"),
            (_running(gauge, pad_wet=True), 0.2, "Fluid bridges the pad contacts"),
        ],
    )


def scenario_tight_then_recover() -> list[dict]:
    gauge = 20
    return _play(
        _order(gauge, volume_ml=24.0),
        [
            (sample(gauge=gauge), 0.0, "Fold accepted"),
            (_good(gauge), 0.0, "Confirmed"),
            (_running(gauge), 0.5, "6 mL in"),
            (_running(gauge, tissue_mmhg=140.0), 0.2, "Pocket tightens"),
            (_running(gauge, tissue_mmhg=25.0), 1.0, "Pressure returns"),
            (_running(gauge, tissue_mmhg=25.0), 0.5, "Locked volume"),
        ],
    )


def scenario_fine_needle() -> list[dict]:
    return _play(
        _order(gauge=25),
        [(sample(gauge=25, punctured=True, tissue=Tissue.SUBCUTIS, tissue_mmhg=25.0), 0.0, "25 G ordered")],
    )


def scenario_twenty_two_gauge() -> list[dict]:
    """Therapy drop is large. Subtraction must keep a real subcutis in the window."""
    gauge = 22
    return _play(
        _order(gauge, volume_ml=12.0),
        [
            (sample(gauge=gauge), 0.0, "Fold accepted"),
            (_good(gauge), 0.0, "Slow test"),
            (_running(gauge), 1.0, "12 mL at 12 mL/min through 22 G"),
        ],
    )


SCENARIOS = {
    "good-cat": ("Good placement, 24 mL", scenario_good_cat),
    "through": ("Needle out the far side", scenario_through_and_through),
    "thin-fold": ("Fold too short, then a retry", scenario_thin_fold),
    "intradermal": ("High pressure in skin", scenario_intradermal),
    "muscle": ("Muscle with pressure in the window", scenario_muscle_overlap),
    "cold": ("Cold bag, then warmed", scenario_cold_bag),
    "fur": ("Coat instead of a skin fold", scenario_fur),
    "shift": ("Fold lost mid-dose", scenario_shift),
    "leak": ("Fluid on the pad", scenario_leak),
    "recover": ("Tight pocket pauses, then finishes", scenario_tight_then_recover),
    "fine-needle": ("25 G refused before a poke", scenario_fine_needle),
    "gauge-22": ("22 G with the needle drop removed", scenario_twenty_two_gauge),
}


def run_scenario(name: str) -> list[dict]:
    try:
        _title, builder = SCENARIOS[name]
    except KeyError as exc:
        known = ", ".join(SCENARIOS)
        raise KeyError(f"unknown scenario {name!r}; known: {known}") from exc
    return builder()


def list_scenarios() -> list[dict]:
    catalog = []
    for name, (title, builder) in SCENARIOS.items():
        catalog.append({"name": name, "title": title, "trace": builder()})
    return catalog
