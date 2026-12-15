"""Read a Jishu AFC digital-thread sample in place. No network or extraction."""
from datetime import datetime, timedelta, timezone
import hashlib
import math
from pathlib import Path
import re
import struct
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from ..load_prediction.measurement import Measurement


# Native 200B-3 SampleMonitor profile. Keys bind both semantics and side of
# acquisition. File numbers are assigned by the monitoring configuration.
CHANNELS = {
    ("input", "SpindleSpeed", "Axis/SP", "SP轴指令速度"): ("spindle_command_rpm", 1000, "r/min"),
    ("output", "SpindleSpeed", "Axis/SP", "SP轴实际速度"): ("spindle_speed_rpm", 1000, "r/min"),
    ("output", "Current", "Axis/SP", "SP轴负载电流"): ("spindle_current_raw", 1, "counts"),
    ("output", "Power", "Spindle", "主轴功率 G432"): ("spindle_power_w", 1, "W"),
}
for axis in "XYZ":
    CHANNELS["input", "LinearPosition", "Axis/" + axis, axis + "轴指令位置"] = (
        f"command_{axis.lower()}_mm", 100000, "mm")
    CHANNELS["output", "LinearPosition", "Axis/" + axis, axis + "轴实际位置"] = (
        f"actual_{axis.lower()}_mm", 100000, "mm")
    CHANNELS["output", "LinearSpeed", "Axis/" + axis, axis + "轴实际速度"] = (
        f"actual_v{axis.lower()}_mm_min", 1000, "mm/min")


def _file(folder, side, name):
    if not name or name in (".", "..") or re.search(r"[/\\:\x00]", name):
        raise ValueError(f"Invalid sample filename: {name!r}")
    path = folder / side / name if side else folder / name
    if isinstance(folder, Path):
        if path.is_symlink() or path.parent.is_symlink() or not path.resolve().is_relative_to(folder):
            raise ValueError(f"Sample path escapes its directory: {name}")
    if not path.is_file():
        raise ValueError(f"Missing sample file: {side}/{name}")
    return path


def _xml(path, tag):
    raw = path.read_bytes()
    if re.search(r"<!DOCTYPE|<!ENTITY", raw.decode("utf-8-sig"), re.I):
        raise ValueError(f"Unexpected XML declaration in {path.name}")
    root = ET.fromstring(raw)
    if root.tag != tag:
        raise ValueError(f"Expected {tag} in {path.name}")
    return root, hashlib.sha256(raw).hexdigest()


def _attr(element, name):
    value = element.get(name, "").strip()
    if not value:
        raise ValueError(f"Missing {element.tag}.{name}")
    return value


def _one(elements, label, optional=False):
    items = list(elements)
    if optional and not items:
        return None
    if len(items) != 1:
        raise ValueError(f"Expected one {label}, found {len(items)}")
    return items[0]


def _spl(path):
    """One native SPL v1 stream. Header bytes 264..271 bind its entire payload."""
    raw = path.read_bytes()
    if len(raw) < 272 or raw[:4] != b"SPL\x00" or struct.unpack_from("<HHI", raw, 4) != (1, 256, 2):
        raise ValueError(f"Unsupported SPL header: {path.name}")
    count, checksum = struct.unpack_from("<II", raw, 264)
    if not count or len(raw) != 272 + count * 8:
        raise ValueError(f"SPL row count or payload size mismatch: {path.name}")
    payload = np.frombuffer(raw, dtype=np.uint8, offset=272)
    if int(payload.sum(dtype=np.uint64)) & 0xffffffff != checksum:
        raise ValueError(f"SPL checksum mismatch: {path.name}")
    pairs = payload.view("<i4").reshape(count, 2)
    return pairs[:, 0], pairs[:, 1], hashlib.sha256(raw).hexdigest()


def _measurement(folder, sample, idle, scales):
    channels, values, units, files = {}, {}, {}, set()
    lines = rate = None
    for side, xpath in (("input", "Inputs/Input"), ("output", "Outputs/Output")):
        for item in sample.findall(xpath):
            if item.get("Category") != "SampleData":
                continue
            key = (side, _attr(item, "DataType"), _attr(item, "Source"), _attr(item, "Name"))
            if key not in CHANNELS:
                raise ValueError(f"Unsupported SPL channel: {key}")
            field, default, unit = CHANNELS[key]
            divisor = scales.get(field, default)
            if type(divisor) not in (int, float) or not math.isfinite(divisor) or divisor <= 0:
                raise ValueError(f"Invalid SPL divisor: {field}")
            hz = float(_attr(item, "SampleRate"))
            if not math.isfinite(hz) or hz <= 0 or (rate is not None and rate != hz):
                raise ValueError(f"Invalid or inconsistent SampleRate: {field}")
            rate = hz
            name = _attr(item, "Path")
            relative = side + "/" + name
            if field in values or relative.casefold() in files:
                raise ValueError(f"Duplicate SPL channel or path: {field}")
            files.add(relative.casefold())
            line, raw, sha = _spl(_file(folder, side, name))
            if lines is None:
                lines = line.copy()
            elif not np.array_equal(line, lines):
                raise ValueError(f"SPL row count or NC line sequence differs: {relative}")
            values[field] = raw.astype(np.float64) / divisor
            units[field] = unit
            channels[field] = dict(path=relative, sha256=sha, divisor=divisor, unit=unit)
    required = {"spindle_speed_rpm", "spindle_power_w"}
    if not idle:
        required.update(f"command_{a}_mm" for a in "xyz")
        required.update(f"actual_v{a}_mm_min" for a in "xyz")
    if required - values.keys():
        raise ValueError("Missing SPL channels: " + ", ".join(sorted(required - values.keys())))
    if scales.keys() - values.keys():
        raise ValueError("Unknown SPL channel_scales keys")
    # The controller records one physical NC key per sample, not a sample counter.
    # Preserve row ordinals and never claim that acquisition continuity was proven.
    values["program_line_raw"] = lines.astype(np.float64)
    indices = np.arange(len(lines), dtype=np.int64)
    digest = hashlib.sha256()
    for field, channel in sorted(channels.items()):
        digest.update(field.encode("ascii") + b"\0" + bytes.fromhex(channel["sha256"]))
    metadata = dict(format="jishu.spl.1", sample_rate_hz=rate, sample_period_s=1.0 / rate,
                    units=units, channels=channels, source_sha256=digest.hexdigest(),
                    source_index_semantics="zero-based SPL row ordinal, no hardware sample counter",
                    scaling="explicit overrides" if scales else "200B-3 SampleMonitor physical units")
    source = folder.at if isinstance(folder, zipfile.Path) else str(folder)
    return Measurement(source, indices / rate, values, np.ones(len(lines), dtype=bool), metadata,
                       source_indices=indices)


def read_digital(folder, *, observe=True, options=None):
    """Read one description.xml directory. The planning branch never opens SPL files.

    An explicit idle request permits independent no-load data with no tool,
    NC or process table. Physical no-load and independence remain caller checks.
    """
    opts = {} if options is None else options
    if not isinstance(opts, dict) or type(observe) is not bool or type(opts.get("idle", False)) is not bool:
        raise ValueError("Expected Boolean observe/idle and an options object")
    idle = opts.get("idle", False)
    if not isinstance(folder, zipfile.Path):
        folder = Path(folder).resolve(strict=True)
    sample, description_sha = _xml(_file(folder, "", "description.xml"), "Sample")
    sn = _attr(sample, "SN")
    machine = _one(sample.findall("System"), "System")
    if _attr(machine, "Id") != sn or opts.get("machine_sn", sn) != sn:
        raise ValueError("Machine SN differs from System.Id or the requested machine")
    ids = [x for x in (sample.get("Id"), opts.get("sample_id"),
                       folder.name if folder.name.isdecimal() else None) if x is not None]
    if not ids or not all(isinstance(x, str) and x.strip() and x == ids[0] for x in ids):
        raise ValueError("Missing or conflicting digital sample_id")
    stamp = datetime.strptime(_attr(sample, "Date") + " " + _attr(sample, "Time"), "%Y-%m-%d %H:%M:%S")
    acquired = stamp.replace(tzinfo=timezone(timedelta(hours=8))).isoformat()
    inputs = sample.findall("Inputs/Input")
    signal_paths = {item.get("Path", "").casefold() for item in inputs
                    if item.get("Category") == "SampleData"}

    def source(kind, *, optional=False):
        item = _one((v for v in inputs if v.get("DataType") == kind), kind, optional)
        if item is None:
            return None
        name = _attr(item, "Path")
        suffix = {"GCode": ".nc", "TXT": ".txt", "XML": ".xml"}[kind]
        if not name.casefold().endswith(suffix) or name.casefold() in signal_paths:
            raise ValueError(f"Invalid {kind} business file or reused signal path: {name}")
        return _file(folder, "input", name)

    nc = source("GCode", optional=idle)
    process = None
    context = dict(schema_version="1.0", machine=dict(model=_attr(machine, "Name"), sn=sn))
    if not idle:
        process = source("TXT")
        info, _ = _xml(source("XML"), "ProcessInfo")
        program = _one(info.findall("Program"), "Program")
        if _attr(program, "Main") != nc.name or (program.text or "").strip() not in ("", nc.name):
            raise ValueError("ProcessInfo.Program does not match GCode")
        step = _one(info.findall("CuttingSteps/CuttingStep"), "CuttingStep")
        diameter, teeth = float(_attr(step, "ToolDiameter")), int(_attr(step, "ToolFlutes"))
        if not math.isfinite(diameter) or diameter <= 0 or teeth < 1:
            raise ValueError("Invalid ToolDiameter or ToolFlutes")
        part = _one(info.findall("Part"), "Part")
        context.update(tool=dict(name=_attr(step, "ToolName"), diameter_mm=diameter, flutes=teeth),
                       workpiece=dict(material=_attr(part, "Material")),
                       program_name=Path(nc.name).stem, task=dict(program_id=Path(nc.name).stem))
    scales = opts.get("channel_scales", {})
    if not isinstance(scales, dict):
        raise ValueError("Expected channel_scales object")
    record = _measurement(folder, sample, idle, scales) if observe else None
    return dict(context=context, nc=nc, process=process, sample_id=ids[0], machine_sn=sn,
                acquired_at=acquired, measurement=record, description_sha256=description_sha,
                source_sha256=record.metadata["source_sha256"] if observe else None)
