# SQ-Fold bench controller

First iteration of the delivery set. A normal IV bag stays the fluid source. This package is the decision logic: jaw position limits the needle, a pressure window and a subcutis tip class have to agree before the valve opens, and the pump stops at the clinic-locked volume.

It is a bench controller. It is not a needle, not a calibration for cats or dogs, and not something to use on an animal. The 10–80 mmHg window is a stand-in so the gates can be tested.

```bash
python -m unittest sqfold.test_controller
python -m sqfold
```

The second command serves the case page at http://127.0.0.1:8765.
