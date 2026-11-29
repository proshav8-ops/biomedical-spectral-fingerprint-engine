"""Safety gates for the first controller iteration."""

from __future__ import annotations

import unittest

from sqfold.controller import (
    PHASE_DONE,
    PHASE_FAULT,
    PHASE_INSERTING,
    PHASE_REFUSED,
    TISSUE_CEILING_MMHG,
    TISSUE_FLOOR_MMHG,
)
from sqfold.physics import needle_drop_mmhg
from sqfold.scenarios import run_scenario


def last(name: str) -> dict:
    return run_scenario(name)[-1]


class PhysicsTest(unittest.TestCase):
    def test_therapy_drop_matches_the_validation_calculation(self) -> None:
        # 25 mm regular-wall needle, water at 20 °C, 12 mL/min.
        self.assertAlmostEqual(needle_drop_mmhg(18, 12, 20), 3.1, delta=0.4)
        self.assertAlmostEqual(needle_drop_mmhg(20, 12, 20), 11.6, delta=0.6)
        self.assertAlmostEqual(needle_drop_mmhg(22, 12, 20), 52.5, delta=1.5)
        self.assertGreater(needle_drop_mmhg(25, 12, 20), 300)

    def test_drop_scales_with_rate_and_cold_is_higher(self) -> None:
        warm = needle_drop_mmhg(22, 12, 20)
        self.assertAlmostEqual(needle_drop_mmhg(22, 1, 20), warm / 12, delta=0.2)
        self.assertGreater(needle_drop_mmhg(22, 12, 5), warm)


class GateTest(unittest.TestCase):
    def test_good_placement_finishes_the_locked_volume(self) -> None:
        trace = run_scenario("good-cat")
        self.assertEqual(trace[1]["phase"], "infusing")
        self.assertTrue(trace[1]["valve_open"])
        # A wrong tip class during flow must not stop a good pressure window.
        self.assertEqual(trace[2]["phase"], "infusing")
        done = trace[-1]
        self.assertEqual(done["phase"], PHASE_DONE)
        self.assertEqual(done["delivered_ml"], 24.0)
        self.assertFalse(done["valve_open"])
        self.assertEqual(done["needle_mm"], 0.0)
        self.assertFalse(done["can_retry"])

    def test_through_and_through_never_opens_the_valve(self) -> None:
        trace = run_scenario("through")
        self.assertEqual(trace[-1]["phase"], PHASE_FAULT)
        self.assertTrue(all(not step["valve_open"] for step in trace))
        self.assertEqual(trace[-1]["delivered_ml"], 0.0)
        self.assertLess(trace[-1]["tissue_pressure_mmhg"], TISSUE_FLOOR_MMHG)

    def test_thin_fold_does_not_poke_and_can_move(self) -> None:
        trace = run_scenario("thin-fold")
        self.assertEqual(trace[0]["phase"], PHASE_REFUSED)
        self.assertEqual(trace[0]["needle_mm"], 0.0)
        self.assertTrue(trace[0]["can_retry"])
        self.assertEqual(trace[1]["phase"], PHASE_INSERTING)
        self.assertGreaterEqual(trace[1]["needle_mm"], 4.0)
        self.assertLessEqual(trace[1]["needle_mm"], 10.0)

    def test_high_pressure_and_muscle_stay_shut(self) -> None:
        for name in ("intradermal", "muscle"):
            trace = run_scenario(name)
            self.assertEqual(trace[-1]["phase"], PHASE_FAULT, name)
            self.assertEqual(trace[-1]["delivered_ml"], 0.0, name)
            self.assertTrue(all(not step["valve_open"] for step in trace), name)
        self.assertGreater(
            run_scenario("intradermal")[-1]["tissue_pressure_mmhg"],
            TISSUE_CEILING_MMHG,
        )

    def test_cold_bag_refuses_without_consuming_the_set(self) -> None:
        trace = run_scenario("cold")
        self.assertEqual(trace[0]["phase"], PHASE_REFUSED)
        self.assertTrue(trace[0]["can_retry"])
        self.assertEqual(trace[1]["phase"], PHASE_INSERTING)

    def test_fur_never_gets_fluid(self) -> None:
        done = last("fur")
        self.assertEqual(done["phase"], PHASE_FAULT)
        self.assertEqual(done["delivered_ml"], 0.0)
        self.assertFalse(done["valve_open"])

    def test_shift_and_leak_stop_early_and_lock(self) -> None:
        for name, delivered in (("shift", 6.0), ("leak", 3.0)):
            done = last(name)
            self.assertEqual(done["phase"], PHASE_FAULT, name)
            self.assertEqual(done["delivered_ml"], delivered, name)
            self.assertFalse(done["valve_open"], name)
            self.assertFalse(done["can_retry"], name)

    def test_tight_pocket_pauses_without_discarding_the_dose(self) -> None:
        trace = run_scenario("recover")
        self.assertEqual(trace[3]["phase"], "paused")
        self.assertFalse(trace[3]["valve_open"])
        paused_volume = trace[3]["delivered_ml"]
        self.assertEqual(trace[4]["phase"], "infusing")
        self.assertGreater(trace[4]["delivered_ml"], paused_volume)
        self.assertEqual(trace[-1]["phase"], PHASE_DONE)
        self.assertEqual(trace[-1]["delivered_ml"], 24.0)

    def test_fine_needle_is_refused_before_it_moves(self) -> None:
        done = last("fine-needle")
        self.assertEqual(done["phase"], PHASE_FAULT)
        self.assertEqual(done["needle_mm"], 0.0)
        self.assertEqual(done["delivered_ml"], 0.0)

    def test_twenty_two_gauge_subtracts_the_needle_drop(self) -> None:
        done = last("gauge-22")
        self.assertEqual(done["phase"], PHASE_DONE)
        self.assertEqual(done["delivered_ml"], 12.0)
        # Hub reading during therapy is tissue plus a ~50 mmHg needle drop.
        self.assertGreater(needle_drop_mmhg(22, 12, 22), 40)

    def test_finished_set_cannot_run_again(self) -> None:
        from sqfold.controller import Order, Set
        from sqfold.scenarios import _good, _running, sample

        device = Set(Order(volume_ml=12, gauge=20))
        device.tick(sample(gauge=20), 0.0)
        device.tick(_good(20), 0.0)
        device.tick(_running(20), 1.0)
        again = device.tick(_running(20), 1.0)
        self.assertEqual(again.phase, PHASE_DONE)
        self.assertEqual(again.delivered_ml, 12.0)
        self.assertFalse(again.valve_open)


if __name__ == "__main__":
    unittest.main()
