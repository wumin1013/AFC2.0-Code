"""Tensor training for frozen, prospective spindle update candidates.

The event engine owns identity, chronological release and eligibility.  This
module consumes only released arrays. It never receives validation rounds,
reads production files, selects a version or modifies a parent package.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from ..load_prediction.condition import fit_condition_spec
from ..load_prediction.metrics import quantile_loss
from ..load_prediction.models import ModelConfig
from ..load_prediction.neural import prospective_residual_context, window_batches
from ..load_prediction.samples import NOMINAL_ROUTE, path_features, physical_quantities
from ..spindle_runtime.full_position import DIRECT_SOURCE_POSITION_POLICY, uses_command_domain
from ..spindle_runtime.model import INPUT_COLUMNS, OUTPUT_COLUMNS, PhysicalTrend, SpindlePowerPredictionModel
from ..spindle_runtime.package import numerical_config, state_sha256
from .criteria import coordinates
from .idle import calibrate_base

__all__ = ["calibrate_base", "fit_model", "predict_main", "replace_base"]


def _profile(template, base):
    """Build a fresh profile. An ancestor's qualification and memory do not transfer."""
    fixed = ModelConfig(route=NOMINAL_ROUTE, hidden=128, coefficient_widths=(64, 64),
                        use_condition_effects=False, use_residual_modulation=False,
                        condition_spec=fit_condition_spec([{}]))
    config = deepcopy(template.get("model_config", asdict(fixed)))
    if tuple(config["quantiles"]) != (.05, .5, .95):
        raise ValueError("Spindle training requires the three ordered quantiles")
    execution = deepcopy(template.get("execution", dict(
        window_points=config["window_points"], residual_window_policy="prospective_v1",
        residual_batch_strategy="padded", residual_batch_windows=128)))
    if (execution["residual_window_policy"] != "prospective_v1"
            or execution["window_points"] != config["window_points"]
            or not 1 <= execution["window_points"] <= 256):
        raise ValueError("Unsupported training window policy or width")
    if not isinstance(base, dict):
        raise ValueError("A target-machine dynamic base calibration is required")
    domain = {}
    for kind in ("startup", "braking"):
        levels = [row["level_rpm"] for row in base["event_profiles"] if row["kind"] == kind]
        if not levels:
            raise ValueError(f"Missing {kind} calibration")
        domain[kind] = [min(levels), max(levels)]
    return dict(
        schema="afc.spindle_tensor_profile.1", input_columns=list(INPUT_COLUMNS),
        output_columns=list(OUTPUT_COLUMNS), model_config=config, single_file_package=True,
        base_curve={k: deepcopy(base[k]) for k in ("speeds_rpm", "powers_w")},
        base_event_calibration=domain, execution=execution,
        normalization=deepcopy(template.get("normalization", dict(
            main_mean_w=0., main_scale_w=1., residual_scale_w=1.))),
        prediction_policy=deepcopy(template.get("prediction_policy", dict(
            runtime_contract="afc.spindle_runtime.1.2", position_policy=DIRECT_SOURCE_POSITION_POLICY,
            base_uncertainty_included=False, invalid_cutting_geometry="blocked_not_replaced_by_base"))))


def _network(parent, base, template, *, reset_residual=False):
    if parent is not None:
        template = parent["profile"]
        if not uses_command_domain(template) or list(template["input_columns"]) != list(INPUT_COLUMNS):
            raise ValueError("Source package differs from the command-domain feature contract")
    profile = _profile(template or {}, base)
    model = SpindlePowerPredictionModel(numerical_config(profile, base))
    if parent is not None:
        state = parent["state"]
        # Always rebuild the dynamic base buffers for the destination machine.
        for name in ("main_mean_w", "main_scale_w", "residual_scale_w"):
            if not torch.equal(state[name], getattr(model, name)):
                raise ValueError("Parent state disagrees with normalization: " + name)
        for name in (("main",) if reset_residual else ("main", "residual")):
            part = {k.removeprefix(name + "."): v for k, v in state.items() if k.startswith(name + ".")}
            getattr(model, name).load_state_dict(part, strict=True)
    return model, profile


def _result(model, profile, base, report):
    tensors = model.state_dict()
    profile["model_version"] = "autonomous-" + state_sha256(tensors)
    profile["training_metadata"] = deepcopy(report)
    return dict(state=tensors, profile=profile, base_component=deepcopy(base), report=report)


def replace_base(parent, base):
    """Replace only the calibrated component. The caller replays position statistics."""
    with torch.random.fork_rng(devices=[]):
        model, profile = _network(parent, base, None)
    return _result(model, profile, base, dict(
        action="replace_base", parent_sha256=parent.get("model_sha256"),
        main_sha256=state_sha256(model.main.state_dict()),
        residual_sha256=state_sha256(model.residual.state_dict())))


@torch.no_grad()
def predict_main(package, features):
    """Evaluate the uncorrected main trend using the caller's explicit F and S."""
    config = SimpleNamespace(**package["profile"]["model_config"])
    with torch.random.fork_rng(devices=[]):
        main = PhysicalTrend(config)
    main.load_state_dict({k[5:]: v for k, v in package["state"].items() if k.startswith("main.")})
    return main(torch.as_tensor(features[:, :6], dtype=torch.float32)).numpy()


def _check(record):
    x = np.asarray(record["features"])
    if x.ndim != 2 or x.shape[1] != len(INPUT_COLUMNS):
        raise ValueError("Expected programmed features [N,20]")
    for name in ("feature_valid", "sequence_id", "feed_measured", "rpm_measured",
                 "measured_w", "reference_w", "steady", "residual", "record_id", "operation"):
        if np.shape(record[name]) != (len(x),):
            raise ValueError("Mismatched vector length: " + name)
    for name in ("feature_valid", "steady", "residual"):
        if record[name].dtype.kind != "b":
            raise ValueError("Not a Boolean eligibility vector: " + name)
    used = record["steady"] | record["residual"]
    known = record["feature_valid"]
    if np.any(used & ~known) or not np.isfinite(x[known]).all():
        raise ValueError("A supervised point lacks valid programmed features")
    physical_quantities(x[known, :6])
    if np.any(x[used, :4] <= 0):
        raise ValueError("Non-contact points are not cutting labels")
    if not all(np.isfinite(record[k][used]).all() for k in ("measured_w", "reference_w")):
        raise ValueError("Missing total power or reference for an eligible point")
    if not all(np.isfinite(record[k][record["steady"]]).all() and
               (record[k][record["steady"]] > 0).all() for k in ("feed_measured", "rpm_measured")):
        raise ValueError("Steady points require measured feed and speed")


def _weights(records, masks):
    """Equal mass for rounds, operations, records and eligible positions, in that order."""
    rounds = sum(bool(mask.any()) for mask in masks)
    if not rounds:
        raise ValueError("No eligible positions for this training stage")
    for record, mask in zip(records, masks):
        weights = np.zeros(len(mask), dtype=np.float64)
        operations = np.unique(record["operation"][mask])
        for operation in operations:
            indices = mask & (record["operation"] == operation)
            _, inverse, counts = np.unique(record["record_id"][indices], return_inverse=True, return_counts=True)
            weights[indices] = 1. / (rounds * len(operations) * len(counts) * counts[inverse])
        yield weights


def _main_data(records, cells, policy):
    masks, features = [], []
    for record in records:
        mask = record["steady"].copy()
        x = record["features"][mask, :6].astype(float)
        x[:, 2] = record["feed_measured"][mask]
        x[:, 3] = record["rpm_measured"][mask]
        bins, _ = coordinates(x, policy)
        use = np.zeros(len(x), bool)
        for cell in cells:
            use |= (bins == cell).all(axis=1)
        mask[mask] = use
        masks.append(mask)
        features.append(x[use])
    weights = np.concatenate([w[m] for w, m in zip(_weights(records, masks), masks)])
    labels = np.concatenate([r["measured_w"][m] - r["reference_w"][m] for r, m in zip(records, masks)])
    return np.concatenate(features), labels, weights


def _optimize(module, epochs, lr, batches):
    """A full weighted gradient per epoch, independent of the chunk sizes."""
    optimizer = torch.optim.Adam(module.parameters(), lr=lr)
    module.train()
    history = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for loss in batches():
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        history.append(total)
    module.eval().requires_grad_(False)
    return history


def _fit_main(model, records, cells, policy):
    features, labels, weights = _main_data(records, cells, policy)
    scale = max(float(labels.std()), 1.)
    x, y, w = (torch.as_tensor(arr, dtype=torch.float32) for arr in (features, labels, weights))

    def batches():
        for a, b, weight in zip(x.split(32768), y.split(32768), w.split(32768)):
            yield (((model.main(a) - b) / scale).square() * weight).sum()

    loss = _optimize(model.main, policy["main_epochs"], policy["lr"], batches)
    return dict(points=len(labels), target_scale_w=scale, loss=loss)



@torch.no_grad()
def _residual_data(model, profile, records, main_digest, *, rebuild):
    """Reconstruct the nominal power and target, never use cached residuals."""
    if state_sha256(model.main.state_dict()) != main_digest:
        raise ValueError("Main trend changed before label preparation")
    prepared = []
    masks = [r["residual"] for r in records]
    for record, weights in zip(records, _weights(records, masks)):
        if not record["residual"].any():
            continue
        # Only planned geometry selects context. A missing label changes loss
        # weights, never window boundaries, positions or neighbouring features.
        frame = pd.DataFrame(np.where(record["feature_valid"][:, None], record["features"], np.nan),
                             columns=INPUT_COLUMNS)
        for field in ("sequence_id", "execution_instance", "motion", "path_mm"):
            if field in record:
                frame[field] = record[field]
        selected, indices, windows = prospective_residual_context(frame, profile["execution"]["window_points"])
        physics = torch.as_tensor(record["features"][indices, :6], dtype=torch.float32)
        nominal = torch.cat([model.main(batch) for batch in physics.split(32768)]).numpy()
        weight = weights[indices]
        scored = indices[weight > 0]
        target = np.zeros(len(indices))
        target[weight > 0] = record["measured_w"][scored] - record["reference_w"][scored] - nominal[weight > 0]
        prepared.append((selected, windows, nominal, target, weight))
    if rebuild:
        trend = np.concatenate([g[w > 0] for _, _, g, _, w in prepared]).astype(float)
        errors = np.concatenate([e[w > 0] for _, _, _, e, w in prepared])
        norm = dict(main_mean_w=float(trend.mean()), main_scale_w=max(1., float(trend.std())),
                    residual_scale_w=max(1., float(errors.std())))
        for key, value in norm.items():
            getattr(model, key).fill_(value)
        profile["normalization"] = norm
    windows = []
    for frame, planned, nominal, target, weights in prepared:
        path = path_features(frame, nominal, float(model.main_mean_w), float(model.main_scale_w),
                             model.feed_reference, route=NOMINAL_ROUTE)
        features = torch.as_tensor(path, dtype=torch.float32)
        targets = torch.as_tensor(target / float(model.residual_scale_w), dtype=torch.float32)
        weight = torch.as_tensor(weights, dtype=torch.float32)
        windows.extend((features[loc], targets[loc], weight[loc]) for loc in planned if weights[loc].any())
    if not windows:
        raise ValueError("No supervised windows")
    return windows


def _fit_residual(model, profile, records, policy, digest, *, rebuild):
    windows = _residual_data(model, profile, records, digest, rebuild=rebuild)
    if state_sha256(model.main.state_dict()) != digest:
        raise ValueError("Residual targets do not bind the current main trend")
    execution = profile["execution"]

    def batches():
        for group in window_batches(windows, execution["residual_batch_windows"],
                                    length=lambda item: len(item[0]), strategy=execution["residual_batch_strategy"]):
            x, y, w = (torch.nn.utils.rnn.pad_sequence(values, batch_first=True) for values in zip(*group))
            lengths = torch.tensor([len(item[0]) for item in group])
            known = torch.arange(x.shape[1])[None] < lengths[:, None]
            prediction = model.residual(x, known)
            yield quantile_loss(prediction, y, weights=w, valid=w > 0)

    loss = _optimize(model.residual, policy["residual_epochs"], policy["lr"], batches)
    return dict(windows=len(windows), points=sum(int(r["residual"].sum()) for r in records),
                target_main_sha256=digest, loss=loss)


def fit_model(records, *, action, parent, base, policy, cells, profile=None):
    """Fit one candidate. The registry binds scope and memory before single-file export."""
    calibrate = action in ("init", "transfer", "Ap")
    transfer = action in ("transfer", "transfer_residual")
    if not calibrate and action not in ("Ar", "Arc", "transfer_residual"):
        raise ValueError("Unknown cutting action: " + action)
    if (action == "init") != (parent is None):
        raise ValueError("Only independent initialization may omit the parent package")
    if not transfer and parent is not None:
        if base is not None and base != parent["base_component"]:
            raise ValueError("Cutting updates must retain the active base calibration")
        base = parent["base_component"]
    if type(policy["seed"]) is not int or policy["seed"] < 0 or not np.isfinite(policy["lr"]) or policy["lr"] <= 0:
        raise ValueError("Invalid training seed or learning rate")
    for name in (["main_epochs"] if calibrate else []) + ["residual_epochs"]:
        if type(policy[name]) is not int or policy[name] < 1:
            raise ValueError("Expected positive training budget: " + name)
    if calibrate and (not cells or any(not np.isfinite(policy[k]) or policy[k] <= 0 for k in ("vc_bin", "fz_bin"))):
        raise ValueError("Missing approved calibration cells or bin widths")
    ids = [r["event_id"] for r in records]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or duplicate training events")
    for record in records:
        _check(record)
    if (action == "init" or transfer) and sum(r["residual"].any() for r in records) < 2:
        raise ValueError("A first candidate requires at least two labelled target trials")
    tools = np.concatenate([r["features"][r["feature_valid"], 4:6] for r in records])
    if len(tools) == 0 or not np.all(tools == tools[0]):
        raise ValueError("A condition must have one target tool geometry")
    report = dict(action=action, event_ids=ids, parent_sha256=parent.get("model_sha256") if parent else None,
                  seed=policy["seed"], lr=policy["lr"], optimizer="Adam", gradient_clip=1.,
                  cells=[list(map(int, c)) for c in sorted(cells)] if calibrate else [],
                  tool_geometry=tools[0].tolist(), main_epochs=policy["main_epochs"] if calibrate else 0,
                  residual_epochs=policy["residual_epochs"])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(policy["seed"])
        # Ap starts with a fresh residual network. Transfer uses source cutting
        # parameters as initialization, but never its machine base or position data.
        model, profile = _network(parent, base, profile, reset_residual=action == "Ap")
        if calibrate:
            report["main"] = _fit_main(model, records, cells, policy)
        model.main.eval().requires_grad_(False)
        digest = state_sha256(model.main.state_dict())
        report["main_sha256"] = digest
        report["residual"] = _fit_residual(model, profile, records, policy, digest, rebuild=calibrate)
        if state_sha256(model.main.state_dict()) != digest:
            raise ValueError("Frozen main trend changed during residual training")
        report["residual_sha256"] = state_sha256(model.residual.state_dict())
        if calibrate:
            profile["normalization"]["target_scale_w"] = report["main"]["target_scale_w"]
    return _result(model, profile, base, report)
