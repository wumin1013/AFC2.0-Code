"""Local command/Scope adapters and the shared numeric whole-sequence predictor.

The tasks can infer and check numeric steady masks. File parsing, alignment
and RG export stay on the sample-processing / AFO side.
"""
from pathlib import Path
import json

import numpy as np


def _projection(segment):
    """Geometry used by command_only_v1, including noncontact NC motion."""
    arc = segment.center - segment.start if segment.center is not None else np.zeros(3)
    return dict(line=segment.line, block_length_mm=float(segment.length),
                arc_sweep_rad=float(segment.sweep), arc_radius_mm=float(np.linalg.norm(arc[:2])),
                **{f"start_{a}_mm": float(v) for a, v in zip("xyz", segment.start)},
                **{f"end_{a}_mm": float(v) for a, v in zip("xyz", segment.end)},
                **{f"arc_{a}_mm": float(v) for a, v in zip("ijk", arc)})


def _route(arrays):
    """NC-only path classes, independent of the error or measured coverage."""
    f, known = arrays["features"], arrays["feature_valid"]
    turn = (f[:, 8] > 1e-7) | (f[:, 9] > 1e-7)
    continuous = known[1:] & known[:-1]
    for key in ("sequence_id", "execution_instance", "record_id"):
        continuous &= arrays[key][1:] == arrays[key][:-1]
    entry = ~np.r_[False, continuous]
    exit_ = ~np.r_[continuous, False]
    # -1 unknown, 0 straight, 1 entry, 2 exit, 3 corner, 4 arc, 5 isolated contact.
    return np.select([~known, entry & exit_, entry, exit_, turn, arrays["motion"] != 1],
                     [-1, 5, 1, 2, 3, 4], default=0).astype(np.int64)


def _groups(line, records):
    """A single file is one record unless the context specifies a partition."""
    if records is None:
        return np.zeros_like(line), np.zeros_like(line)
    record_id, operation = np.full_like(line, -1), np.full_like(line, -1)
    for i, spec in enumerate(records):
        lo, hi, category = (spec[k] for k in ("first_line", "last_line", "operation"))
        if any(type(x) is not int for x in (lo, hi, category)) or lo < 1 or hi < lo or category < 0:
            raise ValueError("Invalid record line range or operation")
        mask = (line >= lo) & (line <= hi)
        if not mask.any() or (record_id[mask] >= 0).any():
            raise ValueError("Empty or overlapping record range")
        record_id[mask], operation[mask] = i, category
    if (record_id < 0).any():
        raise ValueError("Record ranges must cover the whole round")
    return record_id, operation


def _bound_process(process_path, arrays):
    from interval_analysis.interval_process_io import read_interval_process

    process = read_interval_process(process_path)
    # The interval reader numbers rows from zero, whereas the model preserves
    # the original TXT index. Bind via source_sequence, including one-based files.
    for field, expected in (("source_sequence", arrays["source_index"]),
                            ("line_no_raw", arrays["line"] - 1), ("s", arrays["path_mm"]),
                            ("ap", arrays["ap_ae_mm"][:, 0]), ("ae", arrays["ap_ae_mm"][:, 1]),
                            ("F_program", arrays["process_feed_mm_min"])):
        if not np.array_equal(process[field].to_numpy(), expected):
            raise ValueError("Process and NC point mappings differ: " + field)
    return process


def prepare(context_path, nc_path, process_path):
    """Freeze prospective source-point inputs, before any measurement is read."""
    from .records import digest, encode
    from .segmentation import segment_plan
    from ..spindle_runtime.full_position import DIRECT_SOURCE_POSITION_POLICY, prepare_full_positions
    from ..spindle_runtime.package import file_sha256
    from ..spindle_runtime.sequence_request import sequence_inputs

    paths = dict(nc_file_sha256=nc_path, process_file_sha256=process_path)
    if not isinstance(context_path, dict):
        paths["context_file_sha256"] = context_path
    hashes = {k: file_sha256(path) for k, path in paths.items()}
    if isinstance(context_path, dict):
        context = json.loads(encode(context_path))
        hashes["context_file_sha256"] = digest(context)
    else:
        context = json.loads(Path(context_path).read_text(encoding="utf-8-sig"))
    tool = context.get("tool", {})
    if (type(tool.get("diameter_mm")) not in (float, int)
            or type(tool.get("flutes")) is not int or tool["flutes"] < 1):
        raise ValueError("Provide the target tool diameter_mm and integer flutes")
    # Validate legacy metadata if supplied. A whole line never establishes point eligibility.
    steady_lines = context.get("steady_lines", [])
    offset = context.get("measurement_line_offset")
    if (offset is not None and type(offset) is not int) or not isinstance(steady_lines, list) or any(
            type(x) is not int or x < 1 for x in steady_lines):
        raise ValueError("Invalid Scope line offset or reviewed steady_lines")
    prepared = prepare_full_positions(nc_path, process_path, context,
                                      position_policy=DIRECT_SOURCE_POSITION_POLICY, command_domain=True)
    arrays, metadata = sequence_inputs(prepared, context)
    if (len(np.unique(arrays["source_index"])) != metadata["source_count"]
            or (arrays["source_index"] < 0).any()):
        raise ValueError("Invalid or duplicate process point identity")
    arrays["process_feed_mm_min"] = prepared["source"].source_feed_mm_min.to_numpy(dtype=np.float64)
    _bound_process(process_path, arrays)
    arrays["expected"] = (arrays["ap_ae_mm"] > 0).all(axis=1)
    arrays["record_id"], arrays["operation"] = _groups(arrays["line"], context.get("records"))
    arrays["route_class"] = _route(arrays)
    labels, summary = segment_plan(arrays)
    arrays.update(labels)
    if any(file_sha256(path) != hashes[k] for k, path in paths.items()):
        raise ValueError("Business input changed during preparation")
    metadata.update(**hashes, program_name=context.get("program_name", Path(nc_path).stem),
                    segmentation=summary, measurement_line_offset=offset,
                    position_offset_mm=context.get("position_offset_mm"),
                    sample_period_s=context.get("sample_period_s"),
                    projection=[_projection(s) for s in prepared["segments"]])
    return arrays, metadata


def export_plan_csv(process_path, arrays, meta, output_path):
    """Export the nine-column ProcessInfo table before any prediction or measurement."""
    import csv
    from io import StringIO
    from .segmentation import verify_plan
    from ..spindle_runtime.package import file_sha256

    source, target = Path(process_path), Path(output_path)
    if file_sha256(source) != meta["process_file_sha256"]:
        raise ValueError("Process file changed after plan preparation")
    table = _bound_process(source, arrays)
    if len(table) != meta["source_count"]:
        raise ValueError("Process file and plan point counts differ")
    verify_plan(arrays, meta)
    lines = source.read_text(encoding=table.attrs["encoding"]).splitlines()
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["N", "S(r/min)", "ap(mm)", "ae(mm)", "F(mm/min)", "s(mm)", "MRR(mm3/s)", "G", "state_code"])

    def number(value):
        return f"{value:.6f}".rstrip("0").rstrip(".")

    for row, code in zip(table.itertuples(index=False), arrays["state_code"], strict=True):
        # TXT field 7 is the original cumulative coordinate. Keep its precision and trailing zeros.
        distance = lines[row.source_file_line - 1].split(maxsplit=8)[6]
        if float(distance) != row.s:
            raise ValueError(f"Process distance mismatch at TXT line {row.source_file_line}")
        writer.writerow([row.N_str, number(row.S), number(row.ap), number(row.ae), number(row.F_program),
                         distance, number(row.MRR), row.gcode_content, int(code)])
    if file_sha256(source) != meta["process_file_sha256"]:
        raise ValueError("Process file changed during plan export")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8-sig", newline="") as stream:
        stream.write(output.getvalue())
    return file_sha256(target)


def infer(arrays, metadata, model_path, correction):
    """Bind just the prospective fields to this complete candidate package."""
    from ..spindle_runtime.package import load_package
    from ..spindle_runtime.sequence_request import SEQUENCE_KEYS, predict_sequence_request

    package = load_package(model_path)
    bound = dict(metadata, model_sha256=package["model_sha256"], model_profile_sha256=package["profile_sha256"])
    power, _, trace = predict_sequence_request(
        {k: arrays[k] for k in SEQUENCE_KEYS}, bound, model_path, position_correction=correction)
    return power, trace


def _idle_reference(frame, measurement, speed, offset):
    """Use the first qualified same-speed no-contact platform per record.

    A whole line must be known noncontact. A mixed line cannot certify a raw
    idle sample solely by its line number. Neither low power nor post-cut
    prediction accuracy selects a reference.
    """
    from ..load_prediction.base_reference import idle_platform_quality
    from ..load_prediction.feed_samples import _blocks
    from ..load_prediction.record_idle import POLICY_VALUES

    t = measurement.time_s
    dt = measurement.metadata["sample_period_s"]
    power = measurement.values["spindle_power_w"]
    lines = measurement.values["program_line_raw"] + offset
    reference = np.full(len(frame), np.nan)
    eligible = frame.no_contact.groupby(frame.line).all()
    eligible = eligible[eligible].index
    for (_, rpm), rows in frame.groupby(["record_id", "spindle_cmd_rpm"]):
        if rpm <= 0:
            continue
        idle_lines = rows.line[rows.line.isin(eligible)]
        if idle_lines.empty:
            continue
        mask = np.isin(lines, idle_lines) & speed["raw_speed_qualified"] & measurement.valid
        for first, end in _blocks(t, mask, dt):
            start = first + int(np.ceil(POLICY_VALUES["stable_hold_s"] / dt))
            if end - start < 4 or (end - start) * dt < POLICY_VALUES["minimum_platform_duration_s"] - 1e-8:
                continue
            platform = idle_platform_quality(t[start:end], power[start:end])
            if platform["passed"]:
                reference[rows.index] = platform["median_w"]
                break
    return reference


def measured_steady(arrays, observation):
    """Recheck the eligible portion of each plateau using the measured feed.

    Use the interval tool's limits, without crossing an alignment gap or
    NC visit. Centering distance keeps the fitted drift numerically stable.
    """
    from interval_analysis.segmentation import SegmentationConfig

    rule = SegmentationConfig()
    feed = observation["feed_measured"]
    candidate = (arrays["steady_candidate"] & (arrays["state_code"] == 2) & ~arrays["review_required"]
                 & arrays["feature_valid"] & arrays["expected"] & observation["residual"]
                 & observation["score"] & observation["spindle_stable"] & (feed > 0)
                 & (observation["rpm_measured"] > 0) & np.isfinite(observation["measured_w"]))
    mrr = np.prod(arrays["ap_ae_mm"], axis=1) * feed / 60.
    accepted = np.zeros(len(feed), bool)
    breaks = ~candidate[1:] | ~candidate[:-1]
    # A continuous plateau may span several NC blocks, and a block may
    # contain several plateaus. A new line alone does not split the evidence.
    for key in ("interval_id", "sequence_id", "execution_instance", "record_id", "command_rpm"):
        breaks |= arrays[key][1:] != arrays[key][:-1]
    edges = np.flatnonzero(np.r_[True, breaks, True])
    for start, stop in zip(edges[:-1], edges[1:]):
        if not candidate[start] or stop - start < rule.steady_min_plateau_points:
            continue
        x, y = arrays["path_mm"][start:stop], mrr[start:stop]
        length, mean = np.ptp(x), np.mean(y)
        if length < rule.min_steady_mm or mean <= rule.mrr_cutting_epsilon:
            continue
        dx = x - np.mean(x)
        slope = np.dot(dx, y - mean) / np.dot(dx, dx)
        if (np.std(y) / mean <= rule.steady_mrr_relative_std_max
                and abs(slope) * length / mean <= rule.steady_mrr_relative_slope_max):
            accepted[start:stop] = True
    return accepted


def observe(arrays, metadata, csv_path, audit=None):
    """Obtain retrospective masks. The task separately gates whole-round quality."""
    import pandas as pd
    from .raw_alignment import locate
    from ..load_prediction.feed_samples import align_spatial_channels, extract_measured_feed
    from ..load_prediction.main_stability import apply_stability_columns, stability_channels
    from ..load_prediction.measurement import COMMAND_POSITION_POLICY, Measurement, read_measurement

    record = csv_path if isinstance(csv_path, Measurement) else read_measurement(
        csv_path, sample_period_s=metadata["sample_period_s"])
    record.require("spindle_power_w", "spindle_speed_rpm", "command_x_mm", "command_y_mm", "command_z_mm")
    if not metadata["projection"]:
        raise ValueError("Missing NC projection geometry")
    projection = pd.DataFrame(metadata["projection"]).set_index("line", verify_integrity=True)
    record, offset, details = locate(record, projection, metadata)
    line_map = {int(v): int(v) + offset for v in np.unique(record.values["program_line_raw"]) if np.isfinite(v)}
    no_contact = (arrays["ap_ae_mm"] >= 0).all(axis=1) & ~arrays["expected"]
    frame = pd.DataFrame({k: arrays[k] for k in ("line", "execution_instance", "segment_mm", "record_id")})
    frame["spindle_cmd_rpm"] = arrays["command_rpm"]
    frame["no_contact"] = no_contact
    channels, speed, _ = stability_channels(frame, record, line_map=line_map)
    reference = _idle_reference(frame, record, speed, offset)
    feed, _, _ = extract_measured_feed(record)
    channels.update(feed_measured=feed, rpm_measured=record.values["spindle_speed_rpm"],
                    measured_w=record.values["spindle_power_w"])
    frame = frame.join(projection, on="line")
    positions = frame.loc[frame.segment_mm.notna() & frame.block_length_mm.notna()]
    aligned, spatial = align_spatial_channels(
        positions, record, channels, line_map=line_map, position_policy=COMMAND_POSITION_POLICY,
        position_offset_mm=details["position_offset_mm"])
    aligned.index = positions.index
    aligned = aligned.reindex(frame.index)
    frame["aligned"] = aligned.aligned.eq(True)
    apply_stability_columns(frame, aligned)
    fields = {k: aligned[k].to_numpy(float) for k in ("measured_w", "feed_measured", "rpm_measured")}
    score = frame.aligned.to_numpy(bool) & np.isfinite(fields["measured_w"])
    cutting = score & arrays["feature_valid"] & arrays["expected"]
    if audit is not None:
        audit.update(details, aligned_points=int(score.sum()), aligned_cutting_points=int(cutting.sum()),
                     issues=spatial["issues"])
    if not cutting.any():
        raise ValueError("No reliable aligned cutting Scope samples: " + " / ".join(spatial["issues"][:4]))
    residual = cutting & np.isfinite(fields["feed_measured"]) & (fields["feed_measured"] >= 0)
    stable = frame.spindle_stable.to_numpy(bool)
    # M03 events have their own time coordinates, never an invented path point.
    idle_state = np.where(score & no_contact & stable, 0, -1).astype(np.int64)
    observed = dict(**fields, score=score, residual=residual, spindle_stable=stable,
                    reference_w=reference, idle_state=idle_state)
    observed["steady"] = measured_steady(arrays, observed)
    return observed


def _number(x):
    return float(x) if np.isfinite(x) else None


def export(arrays, metadata, power, trace, output_dir, observed=None, *, process_path):
    """Restore the original source order, then use the existing AFO/RG validator."""
    from interval_analysis.interval_tool import generate_intervals, PREDICTION_SCHEMA, OUTPUT_NAMES
    from ..spindle_runtime.package import file_sha256
    from ..spindle_runtime.full_position import OUT_COLS

    if file_sha256(process_path) != metadata["process_file_sha256"]:
        raise ValueError("Process file changed after prediction")
    n = metadata["source_count"]
    if power.shape != (n, 5) or trace["source_index"] != arrays["source_index"].tolist():
        raise ValueError("Power and source point identities differ")
    points = [s for s in trace["command_trace"]["samples"] if s["kind"] == "process_point"]
    if len(points) != n:
        raise ValueError("Command trace and source point counts differ")
    rows = []
    for i, values in enumerate(power):
        # The interval tool expects zero-based source row ordinals. Preserve
        # the original process identifier separately even for one-based files.
        row = dict(source_index=i, process_source_index=int(arrays["source_index"][i]),
                   line=int(arrays["line"][i]), point_index0=int(arrays["point_index0"][i]),
                   execution_instance=int(arrays["execution_instance"][i]),
                   segment_mm=_number(arrays["segment_mm"][i]), path_mm=_number(arrays["path_mm"][i]),
                   status=trace["row_status"][i], reason=trace["row_missing_reason"][i],
                   base_is_extrapolation=trace["row_base_is_extrapolation"][i],
                   state_code=int(arrays["state_code"][i]), interval_id=int(arrays["interval_id"][i]),
                   **dict(zip(OUT_COLS, map(_number, values), strict=True)))
        if (points[i]["source_index"] != row["process_source_index"]
                or points[i]["source_line_occurrence"] != row["execution_instance"]
                or any(points[i][k] != row[k] for k in ("line", "point_index0", *OUT_COLS))):
            raise ValueError("Command trace differs from the selected point predictions")
        if observed is not None:
            row.update(measured_w=_number(observed["measured_w"][i]),
                       measurement_aligned=bool(observed["score"][i]))
        rows.append(row)
    details = {k: metadata[k] for k in ("program_name", "context_file_sha256", "process_file_sha256",
                                        "nc_file_sha256")}
    details.update(model_version=trace["model_version"], model_sha256=trace["model_sha256"],
                   total_power_status=trace["status"], interval_kind=trace["interval_kind"],
                   interval_status="nominal_90_percent", process_distance_semantics="cumulative_mm")
    payload = dict(schema=PREDICTION_SCHEMA, metadata=details, rows=rows,
                   command_trace=trace["command_trace"], spindle_startup_events=trace["spindle_startup_events"])
    destination = Path(output_dir)
    destination.mkdir(exist_ok=True, parents=True)
    path = destination / "prediction.json"
    content = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    for name in ("prediction.json", "interval_status.json", *OUTPUT_NAMES):
        output = destination / name
        if output.exists() or output.is_symlink():
            raise FileExistsError("Business export requires a new destination: " + str(output))
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return generate_intervals(process_path, path, destination)
