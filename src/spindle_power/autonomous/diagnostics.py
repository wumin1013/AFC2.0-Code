"""Deterministic, in-memory checks for a newly deployed task image."""
import numpy as np

from . import criteria, records, versions
from .segmentation import PLAN_VERSION, check_sealed


def inspect_pipeline():
    """No mounted inputs, checkpoints, fitting or persistent state."""
    n = 320
    index = np.arange(n)
    lengths = [200, 40, 40, 40]
    width = np.repeat([0., 1., 2., 0.], lengths)
    cutting = width > 0
    a = dict(source_index=index, line=np.repeat([4, 5, 6, 7], lengths),
             point_index0=np.concatenate([np.arange(m) for m in lengths]),
             execution_instance=np.zeros(n, int), record_id=np.zeros(n, int),
             sequence_id=np.zeros(n, int), command_rpm=np.full(n, 5000.),
             path_mm=(index + 1) / 10., process_feed_mm_min=np.full(n, 600.),
             ap_ae_mm=np.c_[np.ones(n), width], expected=cutting, feature_valid=cutting,
             features=np.tile([1., 1., 600., 5000., 10., 3.], (n, 1)))
    a["features"][:, 1] = width
    # Frozen labels from the synthetic S5000 sample, never parsed by the task.
    sizes = [200, 4, 2, 1, 26, 1, 12, 1, 26, 1, 5, 1, 40]
    codes = np.repeat(np.array([0, 1, 4, 3, 2, 3, 4, 3, 2, 3, 4, 5, 0], np.int8), sizes)
    a.update(state_code=codes, interval_id=np.repeat(np.arange(1, 14, dtype=np.int64), sizes),
             review_required=codes == 3, steady_candidate=codes == 2)
    summary = dict(**PLAN_VERSION, process_signature="7fd24900d9c831166d975fd9224ef25a7db3049381c023c8fc98c6de0f566539",
                   source_count=n, interval_count=13, steady_points=52, steady_candidate_points=52,
                   review_points=4, state_point_counts=dict(idle=240, entry=4, steady=52, transition=4,
                                                          nonsteady=19, exit=1),
                   state_interval_counts=dict(idle=2, entry=1, steady=2, transition=4, nonsteady=3, exit=1))
    check_sealed(a, {"segmentation": summary})
    obs = dict(score=np.ones(n, bool), residual=cutting, spindle_stable=cutting,
               feed_measured=np.full(n, 600.), rpm_measured=np.full(n, 5000.),
               measured_w=np.full(n, 500.), reference_w=np.full(n, 200.))
    obs["steady"] = a["steady_candidate"].copy()
    records.check_masks(a, obs)

    policy = dict(vc_bin=1., fz_bin=.1, coverage=.9)
    state = dict(policy=policy, versions={"shared": dict(scopes=[[3, 0]])})
    model = versions.current(state, dict(active={"old": "private"}, shared="shared"),
                             "new", criteria.cells_of(a, policy))
    if model != "shared":
        raise RuntimeError("Unexpected selection for a new speed on the same condition")

    original = np.tile([520., 470., 550., 200., 320.], (n, 1))
    change = np.tile([510., 460., 540., 200., 310.], (n, 1))
    change[200:216, 0] = np.nan
    change[216, 1] = np.nan
    result = criteria.scores(criteria.feedback(a, obs, None),
                             {model: original, "candidate": change, "empty": np.full_like(change, np.nan)},
                             dict.fromkeys(criteria.QUALITY, True), policy)
    candidate = result["scores"]["candidate"]
    if (result["coverage"] != .8 or result["qualified"] or result["no_output_models"] != ["empty"]
            or result["scores"][model]["points"] != 64 or candidate["mae"] != 10.
            or candidate["interval_points"] != 79 or not result["feedback_eligible"]):
        raise RuntimeError("Unexpected common-position, interval or recommendation result")
    return dict(synthetic=True, points=n, intervals=summary["interval_count"],
                steady=int(obs["steady"].sum()), selected=model,
                paired_points=result["points"], interval_points=candidate["interval_points"],
                coverage=result["coverage"], mae_w=candidate["mae"], qualified=result["qualified"])
