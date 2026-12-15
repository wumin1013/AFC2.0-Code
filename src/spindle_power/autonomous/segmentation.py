"""The sample importer computes states. Task consumers check their sealed representation."""
import re

import numpy as np


PLAN_KEYS = {"process_feed_mm_min", "state_code", "interval_id", "review_required", "steady_candidate"}
STATE_NAMES = ("idle", "entry", "steady", "transition", "nonsteady", "exit")
PLAN_VERSION = dict(schema="afc.process_segmentation.1", rule_version="rule-mrr-v9",
                    config_version="segmentation-config-mrr-v9", distance_semantics="cumulative_mm")


def check_sealed(arrays, metadata):
    """Validate tensor identities and label consistency without inferring a single state."""
    info = metadata.get("segmentation")
    if (not isinstance(info, dict) or any(info.get(k) != v for k, v in PLAN_VERSION.items())
            or not re.fullmatch("[0-9a-f]{64}", str(info.get("process_signature", "")))):
        raise ValueError("Missing or unsupported sealed segmentation metadata or version")
    codes, ids = arrays["state_code"], arrays["interval_id"]
    review, eligible = arrays["review_required"], arrays["steady_candidate"]
    feed, path = arrays["process_feed_mm_min"], arrays["path_mm"]
    if (feed.dtype != np.float64 or not np.isfinite(feed).all() or (feed < 0).any()
            or path[0] < 0 or path[-1] <= 0 or (arrays["ap_ae_mm"] < 0).any()):
        raise ValueError("Invalid sealed process_feed_mm_min, path_mm or ap_ae_mm")
    line, visits = arrays["line"], arrays["execution_instance"]
    starts = np.r_[True, line[1:] != line[:-1]]
    counts = {}
    for number, visit in zip(line[starts], visits[starts]):
        if visit != counts.get(number, 0):
            raise ValueError("Invalid execution_instance order")
        counts[number] = visit + 1
    if np.any((visits[1:] != visits[:-1]) & ~starts[1:]):
        raise ValueError("Invalid execution_instance within one line")
    if codes.dtype != np.int8 or (codes < 0).any() or (codes >= len(STATE_NAMES)).any():
        raise ValueError("Invalid state_code")
    if ids.dtype != np.int64 or ids[0] != 1 or not np.isin(np.diff(ids), (0, 1)).all():
        raise ValueError("Invalid interval_id sequence")
    first = np.r_[True, ids[1:] != ids[:-1]]
    if np.any((codes[1:] != codes[:-1]) & ~first[1:]):
        raise ValueError("Inconsistent state_code within interval_id")
    if review.dtype != np.bool_ or eligible.dtype != np.bool_:
        raise ValueError("Invalid review_required or steady_candidate dtype")
    possible = (codes == 2) & ~review & arrays["feature_valid"] & arrays["expected"]
    if np.any(eligible & ~possible):
        raise ValueError("Invalid steady_candidate outside eligible steady points")

    def histogram(values):
        return dict(zip(STATE_NAMES, np.bincount(values, minlength=len(STATE_NAMES)).tolist()))

    observed = dict(source_count=len(codes), interval_count=int(ids[-1]),
                    steady_points=int((codes == 2).sum()), steady_candidate_points=int(eligible.sum()),
                    review_points=int(review.sum()), state_point_counts=histogram(codes),
                    state_interval_counts=histogram(codes[first]))
    for name, value in observed.items():
        if info.get(name) != value:
            raise ValueError("Sealed segmentation metadata differs from tensors: " + name)


def segment_plan(arrays):
    """Use TXT feed and cumulative millimetres, preserving every source visit in file order."""
    import pandas as pd
    from interval_analysis.segmentation import SegmentationConfig, SegmentationPipeline, state_code
    from interval_analysis.segmentation.schemas import RULE_SCORER_VERSION

    source, line, visit, index = (arrays[k] for k in
                                  ("source_index", "line", "execution_instance", "point_index0"))
    path, feed = arrays["path_mm"], arrays["process_feed_mm_min"]
    geometry = arrays["ap_ae_mm"]
    if (not len(source) or len(np.unique(source)) != len(source) or (source < 0).any()
            or (line < 1).any()):
        raise ValueError("Invalid segmentation source point or physical NC line")
    starts = np.r_[True, line[1:] != line[:-1]]
    lines = pd.Series(line[starts])
    visits = lines.groupby(lines, sort=False).cumcount().to_numpy()
    if not np.array_equal(visit, visits[np.cumsum(starts) - 1]):
        raise ValueError("Segmentation execution_instance differs from physical NC visits")
    if (not np.isfinite(path).all() or path[0] < 0 or path[-1] <= 0 or (np.diff(path) < 0).any()):
        raise ValueError("Segmentation needs physical nondecreasing cumulative path_mm with positive span")
    if (feed.dtype != np.float64 or not np.isfinite(feed).all() or (feed < 0).any()
            or not np.isfinite(geometry).all() or (geometry < 0).any()):
        raise ValueError("Segmentation needs finite nonnegative process_feed_mm_min and ap_ae_mm")
    frame = pd.DataFrame(dict(source_index=source, line_no_raw=line - 1, N_str=["N" + str(n) for n in line],
                              input_path_cumulative=path, ap=geometry[:, 0], ae=geometry[:, 1], F_program=feed))
    config = SegmentationConfig()
    result = SegmentationPipeline(config).run(frame)
    diag = result.diagnostics
    distance = diag["path"]
    if (not diag["postprocess_validation_passed"] or not distance["is_physical"]
            or not distance["input_cumulative_valid"] or distance["used_nonphysical_fallback"]):
        raise ValueError("Six-state segmentation failed structural or cumulative path validation")
    points, intervals = result.point_labels, result.intervals
    for key, expected in (("source_index", source), ("line_no_raw", line - 1),
                          ("line_point_index", index), ("path_end", path)):
        if not np.array_equal(points[key].to_numpy(), expected):
            raise ValueError("Six-state segmentation changed source point mapping: " + key)
    # SEG0001 is stored as integer 1 in the numeric packet. Never join by NC line alone.
    intervals = intervals.set_index("interval_id", verify_integrity=True)
    ids = intervals.index.get_indexer(points["interval_id"])
    if (ids < 0).any() or not np.array_equal(np.unique(ids), np.arange(len(intervals))):
        raise ValueError("Six-state interval membership does not cover the process points")
    codes = points["state_code"].to_numpy(dtype=np.int8)
    review = (points["review_required"].to_numpy(bool)
              | intervals["review_required"].to_numpy(bool)[ids])
    high = intervals["confidence_level"].eq("high").to_numpy()[ids]
    steady = codes == state_code("steady")
    eligible = steady & high & ~review & arrays["feature_valid"] & arrays["expected"]
    fields = dict(state_code=codes, interval_id=ids.astype(np.int64) + 1, review_required=review,
                  steady_candidate=eligible)
    summary = dict(schema="afc.process_segmentation.1", rule_version=RULE_SCORER_VERSION,
                   config_version=config.config_schema_version, process_signature=diag["process_signature"],
                   distance_semantics="cumulative_mm", source_count=len(source), interval_count=len(intervals),
                   steady_points=int(steady.sum()), steady_candidate_points=int(eligible.sum()),
                   review_points=int(review.sum()), state_point_counts=diag["state_point_counts"],
                   state_interval_counts=diag["state_interval_counts"])
    return fields, summary


def verify_plan(arrays, metadata):
    """Strict source verification is performed at import, before sealing the task inputs."""
    expected, summary = segment_plan(arrays)
    for key, values in expected.items():
        if arrays[key].dtype != values.dtype or not np.array_equal(arrays[key], values):
            raise ValueError("Six-state segmentation differs from process tensors: " + key)
    if metadata.get("segmentation") != summary:
        raise ValueError("Six-state segmentation metadata differs from process tensors")
