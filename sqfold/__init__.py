"""SQ-Fold bench controller.

First iteration of the delivery set: a normal IV bag, a valve that stays shut
until the sensors agree, and a pump that stops at a locked volume.

This is not a device for use on an animal. The pressure window and the tissue
classes are provisional bench limits, not a clinical calibration.
"""

from sqfold.controller import PHASE_DONE, PHASE_FAULT, PHASE_REFUSED, Order, Sample, Set
from sqfold.physics import Tissue

__all__ = [
    "Order",
    "PHASE_DONE",
    "PHASE_FAULT",
    "PHASE_REFUSED",
    "Sample",
    "Set",
    "Tissue",
]
