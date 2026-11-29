"""Valve and pump decisions for one single-use set.

The needle command never exceeds the measured fold minus a margin. The valve
opens only when that fold, a real puncture, a pressure window, and a subcutis
tip class all agree. After fluid is moving, the tip class is ignored.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from sqfold.physics import USABLE_GAUGES, Tissue, tissue_pressure_mmhg

PHASE_READY = "ready"
PHASE_REFUSED = "refused"
PHASE_INSERTING = "inserting"
PHASE_INFUSING = "infusing"
PHASE_PAUSED = "paused"
PHASE_DONE = "done"
PHASE_FAULT = "fault"

# Provisional bench limits. Replace with phantom measurements before any animal.
FOLD_MARGIN_MM = 6.0
MIN_STROKE_MM = 4.0
TEST_RATE_ML_MIN = 1.0
TEMP_MIN_C = 15.0
TEMP_MAX_C = 40.0
TISSUE_FLOOR_MMHG = 10.0
TISSUE_CEILING_MMHG = 80.0
PUNCTURE_TIMEOUT_MIN = 0.15
PAUSE_TIMEOUT_MIN = 0.5

_FINISHED = (PHASE_DONE, PHASE_FAULT)


@dataclass
class Order:
    """Clinic lock. The person at the animal cannot change these."""

    volume_ml: float
    therapy_rate_ml_min: float = 12.0
    gauge: int = 20
    max_stroke_mm: float = 10.0

    def __post_init__(self) -> None:
        if self.volume_ml <= 0:
            raise ValueError("volume must be positive")
        if self.therapy_rate_ml_min <= 0:
            raise ValueError("rate must be positive")
        if self.max_stroke_mm < MIN_STROKE_MM:
            raise ValueError("max stroke is shorter than the minimum insertion")


@dataclass
class Sample:
    """One sensor instant. Tissue is ignored once the valve has opened."""

    fold_mm: float
    punctured: bool
    hub_pressure_mmhg: float
    pad_wet: bool
    tissue: Tissue
    fluid_temp_c: float
    pad_on_skin: bool
    jaws_holding: bool


@dataclass
class Status:
    phase: str
    valve_open: bool
    needle_mm: float
    delivered_ml: float
    reason: str
    tissue_pressure_mmhg: float | None
    can_retry: bool

    def as_dict(self) -> dict:
        data = asdict(self)
        data["tissue_pressure_mmhg"] = (
            None
            if self.tissue_pressure_mmhg is None
            else round(self.tissue_pressure_mmhg, 2)
        )
        data["delivered_ml"] = round(self.delivered_ml, 3)
        data["needle_mm"] = round(self.needle_mm, 2)
        return data


class Set:
    def __init__(self, order: Order) -> None:
        self.order = order
        self.phase = PHASE_READY
        self.valve_open = False
        self.needle_mm = 0.0
        self.delivered_ml = 0.0
        self.reason = "cap off, line closed"
        self.tissue_pressure_mmhg: float | None = None
        self.can_retry = True
        self._insert_min = 0.0
        self._pause_min = 0.0
        self._entered = False

    def tick(self, sample: Sample, dt_min: float = 0.0) -> Status:
        if dt_min < 0:
            raise ValueError("time step cannot be negative")
        if self.phase in _FINISHED:
            self.valve_open = False
            self.needle_mm = 0.0
            return self._status()
        if self.phase in (PHASE_READY, PHASE_REFUSED):
            self._begin(sample)
            return self._status()
        if self.phase == PHASE_INSERTING:
            self._wait_for_puncture(sample, dt_min)
            if self.phase == PHASE_INFUSING and dt_min > 0:
                self._while_flowing(sample, dt_min)
            return self._status()
        self._while_flowing(sample, dt_min)
        return self._status()

    def _begin(self, sample: Sample) -> None:
        self.tissue_pressure_mmhg = None
        if self.order.gauge not in USABLE_GAUGES:
            self._fault(
                "this needle is too fine for the hub sensor to see tissue pressure"
            )
            return
        if not (TEMP_MIN_C <= sample.fluid_temp_c <= TEMP_MAX_C):
            self._refuse("fluid temperature is outside 15–40 °C")
            return
        if not sample.pad_on_skin:
            self._refuse("pad is not on skin")
            return
        stroke = sample.fold_mm - FOLD_MARGIN_MM
        if stroke < MIN_STROKE_MM:
            self._refuse("fold is shorter than the stroke plus the 6 mm margin")
            return
        self.needle_mm = min(stroke, self.order.max_stroke_mm)
        self.phase = PHASE_INSERTING
        self.can_retry = False
        self._entered = True
        self._insert_min = 0.0
        self.reason = "needle advancing inside the fold, valve shut"
        self.valve_open = False

    def _wait_for_puncture(self, sample: Sample, dt_min: float) -> None:
        if not sample.punctured:
            self._insert_min += dt_min
            if self._insert_min >= PUNCTURE_TIMEOUT_MIN:
                self._fault("no puncture release; jaws may be on fur")
                return
            self.reason = "waiting for the puncture release"
            self.valve_open = False
            return
        self._confirm(sample)

    def _confirm(self, sample: Sample) -> None:
        if sample.pad_wet:
            self._fault("pad is already wet")
            return
        if not sample.jaws_holding or not sample.pad_on_skin:
            self._fault("fold was lost before the valve opened")
            return
        tissue_p = tissue_pressure_mmhg(
            sample.hub_pressure_mmhg,
            self.order.gauge,
            TEST_RATE_ML_MIN,
            sample.fluid_temp_c,
        )
        self.tissue_pressure_mmhg = tissue_p
        if tissue_p < TISSUE_FLOOR_MMHG:
            self._fault(
                "test pressure is near zero; tip may be out the far side of the skin"
            )
            return
        if tissue_p > TISSUE_CEILING_MMHG:
            self._fault("test pressure is high; skin or a pocket that will hurt")
            return
        if sample.tissue is not Tissue.SUBCUTIS:
            self._fault("tip class is not subcutis; valve stays shut")
            return
        self.phase = PHASE_INFUSING
        self.valve_open = True
        self._pause_min = 0.0
        self.reason = "pressure window and subcutis class agree"

    def _while_flowing(self, sample: Sample, dt_min: float) -> None:
        if not sample.jaws_holding or not sample.pad_on_skin:
            self._fault("fold lost while fluid was moving")
            return
        if sample.pad_wet:
            self._fault("fluid on the pad")
            return
        tissue_p = tissue_pressure_mmhg(
            sample.hub_pressure_mmhg,
            self.order.gauge,
            self.order.therapy_rate_ml_min,
            sample.fluid_temp_c,
        )
        self.tissue_pressure_mmhg = tissue_p
        if tissue_p > TISSUE_CEILING_MMHG:
            self.phase = PHASE_PAUSED
            self.valve_open = False
            self._pause_min += dt_min
            self.reason = "pocket pressure is high; pump paused"
            if self._pause_min >= PAUSE_TIMEOUT_MIN:
                self._fault("pocket stayed tight")
            return
        if tissue_p < TISSUE_FLOOR_MMHG:
            self._fault("pressure collapsed while fluid was moving")
            return
        self.phase = PHASE_INFUSING
        self.valve_open = True
        self._pause_min = 0.0
        self.delivered_ml = min(
            self.order.volume_ml,
            self.delivered_ml + self.order.therapy_rate_ml_min * dt_min,
        )
        if self.delivered_ml >= self.order.volume_ml - 1e-9:
            self.delivered_ml = self.order.volume_ml
            self.phase = PHASE_DONE
            self.valve_open = False
            self.needle_mm = 0.0
            self.can_retry = False
            self.reason = "locked volume delivered, needle retracted, set finished"
            return
        self.reason = "pump running; tip class is not being used"

    def _refuse(self, reason: str) -> None:
        self.phase = PHASE_REFUSED
        self.valve_open = False
        self.needle_mm = 0.0
        self.can_retry = not self._entered
        self.reason = reason

    def _fault(self, reason: str) -> None:
        self.phase = PHASE_FAULT
        self.valve_open = False
        self.needle_mm = 0.0
        self.can_retry = False
        self.reason = reason

    def _status(self) -> Status:
        return Status(
            phase=self.phase,
            valve_open=self.valve_open,
            needle_mm=self.needle_mm,
            delivered_ml=self.delivered_ml,
            reason=self.reason,
            tissue_pressure_mmhg=self.tissue_pressure_mmhg,
            can_retry=self.can_retry,
        )
