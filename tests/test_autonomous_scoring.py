"""Synthetic, no-fit checks for paired metrics and the first validation round."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spindle_power.autonomous import criteria, decisions, records


POLICY = dict(version="synthetic", seed=42, lr=.001, main_epochs=1, residual_epochs=1,
              vc_bin=1., fz_bin=.1, eta=.01, coverage=.75, delta=1., epsilon={"*": 2.},
              T_init=10., isolated_programs=["held"], isolated_parts=["reserved"], **{"lambda": 0.})
QUALITY = dict.fromkeys(criteria.QUALITY, True)


def sample():
    """Four cutting points in two speed cells and two steady idle points."""
    cutting = np.array([True] * 4 + [False] * 2)
    features = np.tile([1., 2., 600., 6000., 10., 3.], (6, 1))
    features[3, 3] = 9000.
    plan = dict(expected=cutting, feature_valid=cutting.copy(), features=features,
                command_rpm=features[:, 3])
    observed = dict(measured_w=np.full(6, 100.), score=np.ones(6, bool), reference_w=np.full(6, 40.),
                    steady=cutting.copy(), residual=cutting.copy(), feed_measured=features[:, 2],
                    rpm_measured=features[:, 3], idle_state=np.where(cutting, -1, 0))
    return criteria.feedback(plan, observed, None)


def prediction(error=0.):
    return np.tile([100. + error, 90., 110., 40., 60. + error], (6, 1))


def test_common_positions_per_metric_and_model_without_output():
    data = sample()
    a, b = prediction(1.), prediction(3.)
    a[0, 0], b[1, 0], a[3, 0] = np.nan, np.nan, 111.
    a[4, 0], b[4, 0] = np.nan, 113.
    data["y"][0], b[1, 4], a[3, 4] = np.nan, np.nan, np.nan
    a[2, 1], b[3, 2], b[1, 1] = np.nan, np.nan, 102.
    output = dict(a=a, b=b, absent=np.full_like(a, np.nan))
    result = criteria.scores(data, output, QUALITY, POLICY)
    assert result["points"] == 2 and result["coverage"] == .5
    assert not result["qualified"] and result["feedback_eligible"]
    assert result["no_output_models"] == ["absent"]
    x, y, absent = (result["scores"][key] for key in output)
    assert (x["mae"], y["mae"]) == (6., 3.)
    assert x["cutting_points"] == y["cutting_points"] == 1
    assert (x["cutting_mae"], y["cutting_mae"]) == (1., 3.)
    assert x["interval_points"] == y["interval_points"] == 2
    assert (x["coverage90"], y["coverage90"]) == (1., .5)
    assert x["full_points"] == y["full_points"] == 3
    assert x["full_mae"] == pytest.approx(13 / 3) and y["full_mae"] == 3.
    assert x["idle_points"]["steady"] == y["idle_points"]["steady"] == 1
    assert y["idle_mae"]["steady"] == 3. and y["idle_bias"]["steady/6000.0"] == -8.
    assert absent["mae"] is None and absent["points"] == absent["interval_points"] == 0
    assert decisions.gain(result["scores"], "a", "absent") is None
    records.encode(result)  # Receipts reject NaN/Inf.


def test_one_unobserved_cell_is_diagnostic_and_coverage_boundary_is_inclusive():
    data, a, b = sample(), prediction(), prediction(2.)
    data["measured_w"][3] = np.nan
    b[:, 2] = np.nan  # An unavailable interval does not invalidate the point prediction.
    result = criteria.scores(data, dict(a=a, b=b), QUALITY, POLICY)
    assert result["missing_cells"] == [[4, 0]]
    assert result["coverage"] == POLICY["coverage"] and result["qualified"]
    assert result["scores"]["a"]["coverage90"] == 1.
    assert result["scores"]["b"]["coverage90"] is None
    assert result["scores"]["b"]["mae"] == 2.


def test_unavailable_idle_speed_is_not_a_same_speed_bias():
    data = sample()
    data["command_rpm"][4:] = np.nan
    result = criteria.scores(data, dict(a=prediction(2.)), QUALITY, POLICY)
    assert result["scores"]["a"]["idle_bias"] == {}
    assert result["scores"]["a"]["idle_mae"]["steady"] == 2.
    records.encode(result)


@pytest.mark.parametrize("case", ["empty_plan", "no_measurements", "disjoint", "all_absent", "cold"])
def test_empty_domains_and_absent_predictions(case):
    data, a, b = sample(), prediction(), prediction()
    if case == "empty_plan":
        data["expected"][:] = data["valid"][:] = False
    if case == "no_measurements":
        data["score"][:] = False
    if case == "disjoint":
        a[:2, 0] = b[2:4, 0] = np.nan
    if case == "all_absent":
        a[:] = b[:] = np.nan
    result = criteria.scores(data, {} if case == "cold" else dict(a=a, b=b), QUALITY, POLICY)
    assert result["coverage"] == (None if case == "empty_plan" else 0.)
    assert result["points"] == 0 and not result["qualified"]
    assert result["no_output_models"] == (["a", "b"] if case == "all_absent" else [])
    assert all(x["mae"] is None for x in result["scores"].values())
    assert result["feedback_eligible"] == (case not in ("empty_plan", "no_measurements"))


def event(order, *, purpose="development", program="P", part="work"):
    e = dict(machine_sn="M", event_id=f"e{order}", order=order, program=program, part=part,
             tool="T", material="Al", parameter_group="G", purpose=purpose)
    return dict(condition="c", route="r", event=e, plan_sha256=f"plan{order}",
                metadata=dict(nc_file_sha256="nc", diameter_mm=10., teeth=3))


def advance(machine, entry, data, output, quality=QUALITY):
    key = entry["event"]["event_id"]
    doc = dict(quality=quality, source_sha256="source" + key, sha256="obs" + key)
    result = criteria.scores(data, output, quality, POLICY)
    chosen = dict(active="old" if "old" in output else None)
    return decisions.advance(None, machine, entry, data, doc, result, chosen, lambda: key)


def test_good_labels_are_released_without_predictions_but_low_coverage_closes_first_target():
    machine = records.empty_machine("M", POLICY)
    first = advance(machine, event(1), sample(), {})
    assert first["released"] and not first["evaluation"]["qualified"]
    c = machine["conditions"]["c"]
    c["pending"]["r"] = dict(parent=decisions.parents(c), owner="batch", initial=True,
                              candidates={"init": "new"}, required={}, protection={})
    new = prediction()
    new[:2, 0] = np.nan
    second = advance(machine, event(2), sample(), dict(new=new))
    verdict, = second["decisions"]
    assert verdict["action"] == "A0" and verdict["mae"] == {"init": 0.}
    assert verdict["reasons"]["init"] == "insufficient_coverage"
    assert not c["offers"] and not c["pending"] and c["history"] == ["e1", "e2"]
    with pytest.raises(ValueError, match="out-of-order"):
        advance(machine, event(2), sample(), {})


def test_first_return_with_low_coverage_blocks_only_the_shared_candidate():
    machine = records.empty_machine("M", POLICY)
    c = records.condition_for(machine, event(1))
    machine["conditions"]["c"] = c
    c["routes"]["r"] = dict(program="P", group="G", cells=[[3, 0]], nc="nc")
    c["pending"]["other"] = dict(parent=decisions.parents(c), owner="batch", initial=False,
                                 candidates={"Ar": "private", "Ap": "joint"},
                                 required={"r": "P"}, protection={})
    joint = prediction()
    joint[:2, 0] = np.nan
    row = advance(machine, event(1), sample(), dict(old=prediction(10.), joint=joint))
    evidence = row["decisions"][0]["evidence"]
    assert evidence["gains"]["Ap"] == 10. and not evidence["qualified"]
    later = advance(machine, event(2), sample(), dict(old=prediction(10.), joint=prediction()))
    assert later["decisions"][0]["evidence"]["event_id"] == "e1"
    target = dict(event(3), route="other")
    verdict, = decisions._judge(c, target, {"active": "old"},
                                dict(old=dict(mae=10.), private=dict(mae=3.), joint=dict(mae=0.)), POLICY)
    assert verdict["action"] == "Ar" and verdict["reasons"]["Ap"] == "protection_failed:P"


def test_quality_quarantine_and_no_label_are_independent_of_numeric_score():
    machine = records.empty_machine("M", POLICY)
    output = dict(old=prediction())
    bad = advance(machine, event(1), sample(), output, dict(QUALITY, healthy=False))
    assert bad["evaluation"]["scores"]["old"]["mae"] == 0.
    assert not bad["evaluation"]["quality_ok"] and not bad["released"]
    blind = event(2, purpose="isolated", program="held", part="reserved")
    held = advance(machine, blind, sample(), output)
    assert held["status"] == "isolated" and not held["released"] and not machine["conditions"]
    data = sample()
    data["y"][:] = np.nan
    no_label = advance(machine, event(3), data, output)
    assert no_label["evaluation"]["qualified"] and not no_label["released"]
    assert no_label["status"] == "no_training_labels" and not machine["conditions"]["c"]["history"]


def test_low_coverage_cannot_accept_a_cutting_or_base_change():
    machine = records.empty_machine("M", POLICY)
    c = records.condition_for(machine, event(1))
    c["pending"]["r"] = dict(parent=decisions.parents(c), owner="batch", initial=False,
                             candidates={"Ar": "new"}, required={}, protection={})
    scores = dict(old=dict(mae=20.), new=dict(mae=0.))
    chosen = dict(active="old", base="new")
    verdict, = decisions._judge(c, event(1), chosen, scores, POLICY, qualified=False)
    assert verdict["action"] == "A0" and verdict["gains"]["Ar"] == 20.
    assert not c["offers"] and not c["pending"]
    cal = machine["calibration"] = dict(required={"r": "P"}, protection={})
    assert decisions._base_check(machine, "r", chosen, scores, qualified=False)
    assert not cal["ready"] and cal["protection"]["r"]["gain"] == 20.


def test_invalid_tensor_is_not_treated_as_a_missing_prediction():
    with pytest.raises(ValueError, match="bad.*6 rows"):
        criteria.scores(sample(), {"bad": prediction()[:1]}, QUALITY, POLICY)
