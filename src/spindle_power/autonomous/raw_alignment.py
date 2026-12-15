"""Resolve a retrospective NC visit from command XYZ. No power or feed is used."""
from dataclasses import replace

import numpy as np

from ..load_prediction.feed_samples import _channel, _measurement_arrays, _project


_TOL = .1  # mm, same tube as align_spatial_channels
_MISSING = "No reliable aligned Scope samples: "


def _geometry(projection):
    start, end = (projection[[f"{side}_{a}_mm" for a in "xyz"]].to_numpy(float)
                  for side in ("start", "end"))
    fixed = np.abs(end - start) < 1e-8
    fixed[projection.arc_radius_mm.to_numpy() > 0, :2] = False
    return start, end, fixed


def _translation(projection, xyz, moving, raw, delta):
    """Machine minus NC. A fixed axis during motion supplies a transverse constraint."""
    start, end, fixed = _geometry(projection)
    if raw is not None:
        rows = projection.index.get_indexer(raw + delta)
    answer = []
    for axis in range(3):
        held = moving & np.r_[False, np.abs(np.diff(xyz[:, axis])) < 1e-8]
        if raw is None:
            # Match distinct levels rather than weighting a long pass more heavily.
            levels, count = np.unique(xyz[held, axis].round(5), return_counts=True)
            known = np.unique(start[fixed[:, axis], axis])
            votes = (levels[count >= 3, None] - known).ravel()
        else:
            use = held & (rows >= 0) & fixed[rows, axis]
            votes = xyz[use, axis] - start[rows[use], axis]
            if not len(votes):
                # Collinear moves do not constrain translation along the path.
                # Require two independent recorded line transitions there.
                j = np.flatnonzero(moving[1:] & (rows[1:] >= 0) & (rows[:-1] >= 0)
                                   & (rows[1:] == rows[:-1] + 1))
                continuous = np.linalg.norm(end[rows[j]] - start[rows[j + 1]], axis=1) < 1e-8
                j = j[continuous & (np.linalg.norm(xyz[j + 1] - xyz[j], axis=1) <= _TOL)]
                votes = xyz[j, axis] - end[rows[j], axis]
                if len(votes) < 2:
                    return None
        if not len(votes):
            return None
        offsets, counts = np.unique(votes.round(5), return_counts=True)
        winners = offsets[counts == counts.max()]
        if len(winners) != 1 or (raw is not None and counts.max() * 2 <= len(votes)):
            return None
        answer.append(float(np.median(votes[votes.round(5) == winners[0]])))
    return np.array(answer)


def _projected(projection, index, points):
    row = projection.iloc[index:index + 1]
    pos, error = _project(row, points)
    return (error <= _TOL) & (pos >= -1e-8) & (pos <= row.block_length_mm.iloc[0] + 1e-8)


def _recorded(projection, xyz, moving, raw, supplied, line_offset):
    """Compare physical-line base hypotheses on moving observations only."""
    candidates = []
    offsets = (0, 1) if line_offset is None else (line_offset,)
    for delta in offsets:
        shift = supplied if supplied is not None else _translation(projection, xyz, moving, raw, delta)
        if shift is None:
            continue
        rows = projection.index.get_indexer(raw + delta)
        matched = moving & (rows >= 0)
        hits = 0
        for k in np.unique(rows[matched]):
            use = matched & (rows == k)
            hits += int(_projected(projection, k, xyz[use] - shift).sum())
        if hits * 2 > matched.sum():
            candidates.append((hits, delta, shift))
    candidates.sort(key=lambda x: -x[0])
    if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
        raise ValueError(_MISSING + "cannot confirm program_line_raw base and position_offset_mm from command XYZ")
    return candidates[0]


def _unlabelled(projection, points, valid):
    """Only unique, order-consistent projections may serve as interpolation support."""
    start, end, _ = _geometry(projection)
    low, high = np.minimum(start, end), np.maximum(start, end)
    radii = projection.arc_radius_mm.to_numpy()
    arc = radii > 0
    centres = start[:, :2] + projection[["arc_i_mm", "arc_j_mm"]].to_numpy()
    low[arc, :2] = centres[arc] - radii[arc, None]
    high[arc, :2] = centres[arc] + radii[arc, None]
    rank = np.full(len(points), -1, int)
    count = np.zeros(len(points), int)
    for k in range(len(projection)):
        inside = (points >= low[k] - _TOL) & (points <= high[k] + _TOL)
        ids = np.flatnonzero(valid & inside.all(axis=1))
        if not len(ids):
            continue
        ids = ids[_projected(projection, k, points[ids])]
        count[ids] += 1
        rank[ids] = k
    ids = np.flatnonzero(count == 1)
    ranks = rank[ids]
    ordered = ((ranks >= np.maximum.accumulate(ranks))
               & (ranks <= np.minimum.accumulate(ranks[::-1])[::-1]))
    ids = ids[ordered]
    allowed = np.zeros(len(points), bool)
    allowed[ids] = True
    # The shared projector groups visits before applying its validity mask.
    # Keep an interrupted visit together but never interpolate across the gap.
    visits = np.full(len(points), np.nan)
    for k in np.unique(rank[ids]):
        visit = ids[rank[ids] == k]
        visits[visit[0]:visit[-1] + 1] = projection.index[k]
    return visits, allowed, int((count > 1).sum())


def locate(record, projection, metadata):
    """Return a private projector view and a separate provenance record."""
    time, valid = _measurement_arrays(record)
    xyz = np.column_stack([_channel(record, f"command_{a}_mm", len(time)) for a in "xyz"])
    valid &= np.isfinite(xyz).all(axis=1)
    if len(time) < 2 or not valid.any():
        raise ValueError(_MISSING + "insufficient valid command XYZ")
    moving = np.r_[False, valid[1:] & valid[:-1] & (np.linalg.norm(np.diff(xyz, axis=0), axis=1) > 1e-8)]
    shift = metadata.get("position_offset_mm")
    origin = "context" if shift is not None else "command_xyz_nc"
    if shift is not None:
        shift = np.asarray(shift, float)
        if shift.shape != (3,) or not np.isfinite(shift).all():
            raise ValueError("position_offset_mm must contain three finite values")
    if "program_line_raw" in record.values:
        raw = _channel(record, "program_line_raw", len(time))
        if np.any(valid & (~np.isfinite(raw) | (raw != np.rint(raw)))):
            raise ValueError("Invalid program_line_raw in valid measurement samples")
        hits, delta, shift = _recorded(projection, xyz, moving, raw, shift, metadata.get("measurement_line_offset"))
        details = dict(line_source="program_line_raw", measurement_line_offset=delta,
                       geometry_support_samples=hits, ambiguous_samples=0)
    else:
        if shift is None:
            shift = _translation(projection, xyz, moving, None, None)
            if shift is None:
                raise ValueError(_MISSING + "command XYZ cannot uniquely establish position_offset_mm")
        visits, allowed, ambiguous = _unlabelled(projection, xyz - shift, valid)
        details = dict(line_source="command_xyz_nc_order", measurement_line_offset=None,
                       geometry_support_samples=int((allowed & moving).sum()), ambiguous_samples=ambiguous)
        # This private compatibility view carries NC visit IDs, never a raw
        # channel in the caller's sample, plan, or exported measurement.
        delta = 0
        record = replace(record, valid=allowed, values=dict(record.values, program_line_raw=visits))
    details.update(position_offset_mm=shift.tolist(), position_offset_source=origin)
    return record, delta, details
