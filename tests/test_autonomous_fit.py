"""Synthetic measurements only. No production checkpoint or workpiece data."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spindle_power.autonomous.fitting import (
    _main_data, _weights, calibrate_base, fit_model, predict_main, replace_base,
)
from spindle_power.spindle_runtime import load_model
from spindle_power.spindle_runtime.package import load_package, save_package, state_sha256


def idle_file(offset=0., rpm=6000.):
    """One complete 0 -> rpm -> 0 no-load file, with two recovery tails."""
    time = np.arange(0., 9., .01)
    speed = np.interp(time, [0., 2., 2.5, 5., 5.5, 9.], [0., 0., rpm, rpm, 0., 0.])
    power = np.interp(time, [0., 2., 2.2, 2.6, 3., 5., 5.2, 5.6, 6., 9.],
                     [0., 0., 800., 225., 200., 200., -500., -60., 0., 0.])
    return dict(time_s=time, rpm_measured=speed, measured_w=power + offset)


def synthetic_base(rpm=6000.):
    return calibrate_base([idle_file(rpm=rpm)], [idle_file(1., rpm)])["base_component"]


POLICY = dict(seed=42, lr=.001, main_epochs=1, residual_epochs=1, vc_bin=1., fz_bin=.1)


def trial(event_id, rpm=6000.):
    n = 12
    features = np.zeros((n, 20))
    features[:, :6] = [2., 1., .12 * rpm, rpm, 10., 3.]
    features[::2, 1] = 5.
    features[:, 7] = 4.
    features[:, 10] = 1.
    features[:, 13] = np.linspace(0., 1., n)
    return dict(event_id=event_id, features=features, feature_valid=np.ones(n, bool),
                sequence_id=np.zeros(n, int), record_id=np.zeros(n, int), operation=np.zeros(n, int),
                steady=np.ones(n, bool), residual=np.ones(n, bool), reference_w=np.full(n, 200.),
                measured_w=np.arange(n) + features[:, 1] * 150. + 200.,
                feed_measured=np.full(n, .14 * rpm), rpm_measured=np.full(n, rpm))


def synthetic_model(rpm=6000.):
    cells = {(int(np.floor(np.pi * 10 * rpm / 60000)), 0)}
    return fit_model([trial("e1", rpm), trial("e2", rpm)], action="init", parent=None,
                     base=synthetic_base(rpm), policy=POLICY, cells=cells)



@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = synthetic_model()
        path = tmp_path_factory.mktemp("autonomous") / "candidate.pt"
        save_package(path, result["state"], result["profile"], result["base_component"])
        yield path, load_package(path), result["report"]
    finally:
        torch.set_num_threads(old_threads)


def test_first_package_roundtrip_and_command_quantiles(trained):
    path, package, report = trained
    model, profile = load_model(path)
    assert profile["model_config"]["hidden"] == 128
    assert profile["model_config"]["coefficient_widths"] == (64, 64)
    assert profile["base_event_calibration"] == {"startup": [6000., 6000.], "braking": [6000., 6000.]}
    assert report["main_sha256"] == report["residual"]["target_main_sha256"]
    assert report["main"]["points"] == report["residual"]["points"] == 24
    x = trial("e3")["features"]
    assert np.array_equal(predict_main(package, x), model.main(torch.tensor(x[:, :6]).float()).numpy())
    with torch.no_grad():
        p = model(torch.tensor(x[None]), torch.ones((1, len(x)), dtype=torch.bool))[0]
    assert torch.isfinite(p).all() and (p[:, 1] <= p[:, 0]).all() and (p[:, 0] <= p[:, 2]).all()
    assert torch.allclose(p[:, 0], p[:, 3] + p[:, 4])
    assert torch.all(p[:, 3] == 200.)


def test_repeat_fit_and_missing_labels_do_not_change_prospective_windows(trained):
    _, original, _ = trained
    again = synthetic_model()
    assert state_sha256(again["state"]) == state_sha256(original["state"])
    r = trial("e3")
    r["residual"][1:5] = False
    r["steady"][1:5] = False
    r["measured_w"][1:5] = np.nan
    a = fit_model([r], action="Ar", parent=original, base=None, cells=set(), policy=POLICY)
    assert a["report"]["residual"]["windows"] == 1
    assert a["report"]["residual"]["points"] == 8
    r["feature_valid"][1:5] = False
    b = fit_model([r], action="Ar", parent=original, base=None, cells=set(), policy=POLICY)
    assert b["report"]["residual"]["windows"] == 2


def test_four_level_weights_are_balanced_with_missing_samples():
    records = [dict(operation=np.array([1, 1, 1, 2, 3]), record_id=np.array([0, 0, 1, 2, 3])),
               dict(operation=np.array([4]), record_id=np.array([4]))]
    w, v = _weights(records, [np.array([True, True, True, True, False]), np.array([True])])
    np.testing.assert_allclose(w, [1 / 16, 1 / 16, 1 / 8, 1 / 4, 0])
    np.testing.assert_allclose(v, [.5])


def test_measured_physics_only_in_approved_cells():
    r = trial("e")
    r["rpm_measured"][4:] = 3000.
    x, y, w = _main_data([r], {(3, 0)}, POLICY)
    assert len(y) == 4 and np.allclose(x[:, 2], 840.) and np.all(x[:, 3] == 6000.)
    assert np.all(w == .25) and np.all(r["features"][:, 2] == 720.)
    np.testing.assert_allclose(y, (r["measured_w"] - r["reference_w"])[:4])


@pytest.mark.parametrize("action", ["Ar", "Arc", "transfer_residual"])
def test_only_residual_changes(trained, action):
    _, parent, _ = trained
    before = state_sha256(parent["state"])
    records = [trial("a"), trial("b")]
    transfer = action == "transfer_residual"
    if transfer:
        for record in records:
            record["features"][:, 4:6] = (12., 4.)
            record["steady"][:] = False
            record["feed_measured"][:] = np.nan
    result = fit_model(records, action=action, parent=parent, policy=POLICY,
                       base=synthetic_base(7500.) if transfer else None, cells=set())
    assert before == state_sha256(parent["state"])
    old, new = parent["state"], result["state"]
    assert result["profile"]["normalization"] == parent["profile"]["normalization"]
    assert all(torch.equal(old[k], new[k]) for k in old if k.startswith("main."))
    assert any(not torch.equal(old[k], new[k]) for k in old if k.startswith("residual."))
    assert result["report"]["main_epochs"] == 0
    if transfer:
        assert result["report"]["tool_geometry"] == [12., 4.]
        assert new["base_speeds_rpm"][-1] == 7500.


@pytest.mark.parametrize("action", ["Ap", "transfer"])
def test_rebuild_nominal_and_normalization(trained, action):
    _, parent, old_report = trained
    records = [trial("a"), trial("b")]
    records[0]["measured_w"] *= 2.
    records[1]["steady"][:] = False
    result = fit_model(records, action=action, parent=parent, base=parent["base_component"],
                       policy=POLICY, cells={(3, 0)})
    report = result["report"]
    assert report["main"]["points"] == 12
    assert report["residual"]["points"] == 24
    assert report["main_sha256"] != old_report["main_sha256"]
    assert report["main_sha256"] == report["residual"]["target_main_sha256"]
    assert report["residual_sha256"] != old_report["residual_sha256"]
    g = np.concatenate([predict_main(result, r["features"]) for r in records]).astype(float)
    y = np.concatenate([r["measured_w"] - r["reference_w"] for r in records])
    norm = result["profile"]["normalization"]
    assert norm["main_mean_w"] == pytest.approx(g.mean())
    assert norm["residual_scale_w"] == pytest.approx((y - g).std())


def test_replace_only_machine_component(trained):
    _, parent, _ = trained
    replacement = replace_base(parent, synthetic_base(7500.))
    cut = [k for k in parent["state"] if not k.startswith(("base_", "dynamic_base."))]
    assert all(torch.equal(replacement["state"][k], parent["state"][k]) for k in cut)
    assert replacement["state"]["dynamic_base.startup_domain_rpm"][0] == 7500.
    assert replacement["profile"]["base_event_calibration"]["braking"] == [7500., 7500.]
    assert replacement["profile"]["base_curve"]["speeds_rpm"][-1] == 7500.


def test_invalid_evidence_and_parent_state_fail_closed(trained):
    _, parent, _ = trained
    kwargs = dict(parent=parent, base=None, policy=POLICY, cells=set())
    with pytest.raises(ValueError, match="calibration cells"):
        fit_model([trial("x")], action="Ap", **kwargs)
    r = trial("x")
    r["feed_measured"][0] = np.nan
    with pytest.raises(ValueError, match="measured feed"):
        fit_model([r], action="Ap", **dict(kwargs, cells={(3, 0)}))
    with pytest.raises(ValueError, match="duplicate"):
        fit_model([trial("a"), trial("a")], action="Arc", **kwargs)
    with pytest.raises(ValueError, match="target-machine"):
        fit_model([trial("a"), trial("b")], action="transfer_residual", **kwargs)
    forged = dict(parent, state=dict(parent["state"], main_scale_w=torch.tensor(-1.)))
    with pytest.raises(ValueError, match="normalization"):
        replace_base(forged, parent["base_component"])


def test_holdout_cannot_refit_calibration():
    train = [idle_file(2.)]
    a = calibrate_base(train, [idle_file(1.)])
    b = calibrate_base(train, [idle_file(40.)], previous=synthetic_base())
    assert a["base_component"] == b["base_component"]
    assert set(a["report"]["mae_w"]) == {"steady", "startup", "braking"}
    assert b["report"]["mae_w"]["steady"] > a["report"]["mae_w"]["steady"]
    assert b["report"]["previous_mae_w"]["steady"] > b["report"]["mae_w"]["steady"]
    assert b["report"]["validation"][0]["points"]["startup"] > 0
    with pytest.raises(ValueError, match="Duplicate"):
        calibrate_base(train, train)
    with pytest.raises(ValueError, match="exceeds"):
        calibrate_base(train, [idle_file(1., rpm=8000.)])
    with pytest.raises(ValueError, match="Separate complete"):
        calibrate_base(train, [])
