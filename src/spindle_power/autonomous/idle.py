"""Fit a dynamic base component on earlier complete no-load records only."""
from dataclasses import asdict
from hashlib import sha256

import numpy as np
import torch

from ..load_prediction.base_events import _fit, extract_events
from ..load_prediction.base_power import CalibrationConfig, _event_arrays, identify_events
from ..load_prediction.measurement import Measurement
from ..spindle_runtime.model import DynamicBasePower


def _observe(data, config):
    t, rpm, power = (np.asarray(data[k], dtype="<f8") for k in ("time_s", "rpm_measured", "measured_w"))
    if (t.ndim != 1 or t.shape != rpm.shape or t.shape != power.shape
            or not np.isfinite(power).all() or (rpm < 0).any()):
        raise ValueError("Independent no-load files require matching finite time, rpm and power vectors")
    digest = sha256()
    for vector in (t, rpm, power):
        digest.update(vector.tobytes())
    record = Measurement(digest.hexdigest(), t, dict(spindle_power_w=power, spindle_speed_rpm=rpm),
                         np.ones(t.size, dtype=bool))
    events = identify_events(record, config)
    observed = extract_events(record, events, config)
    if observed[1] or not events:
        raise ValueError(f"Missing or incomplete no-load events: {observed[1]}")
    return record, events, observed


def _score(record, events, observed, components):
    # Both models see exactly the same file, onset times and measurement masks.
    # A speed plateau can still contain a power recovery tail.
    time = record.time_s
    steady, commands = _event_arrays(record, events)
    masks = dict(steady=steady, startup=np.zeros(len(time), bool), braking=np.zeros(len(time), bool))
    for event in observed[0]:
        elapsed = time - event["onset_s"]
        transient = (elapsed >= 0) & (elapsed < event["settling_time_s"])
        masks[event["kind"]] |= transient
        steady[transient] = False
    initial = [events[0]["speed_rpm"]]
    if observed[0] and observed[0][0]["index"] == 0:
        raise ValueError("A validation file must start with a settled plateau")
    commands[time < events[0]["command_time_s"]] = initial[0]
    scores = []
    for component in components:
        with torch.no_grad():
            predicted, _, valid = component(torch.from_numpy(time[None]), torch.from_numpy(commands[None]),
                                            torch.tensor(initial, dtype=torch.float64))
        error = np.abs(predicted[0].numpy() - record.values["spindle_power_w"])
        if not valid.all() or not np.isfinite(error).all():
            raise ValueError("No-load validation exceeds a calibrated domain or interrupts an event")
        scores.append({k: float(error[mask].mean()) for k, mask in masks.items() if mask.any()})
    return dict(sha256=record.source, points={k: int(mask.sum()) for k, mask in masks.items()},
                mae_w=scores[0], previous_mae_w=scores[1] if len(scores) > 1 else None)


def calibrate_base(train, validation, previous=None):
    """Return an unselected afc.base.2 fit and matched, file-balanced holdout MAE.

    Caller verifies machine, independence, chronological split, application
    limits and original program protection. Validation never refits the model.
    """
    if not train or not validation:
        raise ValueError("Separate complete no-load calibration and validation files required")
    config = CalibrationConfig()
    fitted = [_observe(data, config) for data in train]
    # The existing leave-one-out fit_event_model refits on all files at the
    # end. Here a single temporal split must keep the scored parameters.
    model = _fit([observed for _, _, observed in fitted], config)
    component = asdict(model)
    components = [DynamicBasePower(component)]
    if previous is not None:
        components.append(DynamicBasePower(previous))
    held = [_observe(data, config) for data in validation]
    digests = [record.source for record, _, _ in fitted + held]
    if len(set(digests)) != len(digests):
        raise ValueError("Duplicate no-load file or calibration/validation leakage")
    files = [_score(*item, components) for item in held]

    def aggregate(field):
        result = {}
        for state in ("steady", "startup", "braking"):
            values = [f[field][state] for f in files if state in f[field]]
            if not values:
                raise ValueError("No validation samples for " + state)
            result[state] = float(np.mean(values))
        return result

    report = dict(train_sha256=digests[:len(train)], validation=files, mae_w=aggregate("mae_w"),
                  previous_mae_w=aggregate("previous_mae_w") if previous is not None else None)
    return dict(base_component=component, report=report)
