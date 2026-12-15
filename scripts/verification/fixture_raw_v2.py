"""Generate synthetic SampleMonitor directories. No network or machine measurements."""
from pathlib import Path
import json
import struct
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autonomous_fixture import scope_files


def _write_spl(path, lines, values):
    data = np.column_stack((lines, values)).round().astype("<i4").tobytes()
    header = bytearray(272)
    struct.pack_into("<4sHHI", header, 0, b"SPL\0", 1, 256, 2)
    struct.pack_into("<II", header, 264, len(lines), sum(data) & 0xffffffff)
    path.write_bytes(header + data)


def digital_fixture(folder, *, idle=False):
    """Create one synthetic directory, with the same physical points as scope_files."""
    folder = Path(folder)
    incoming = folder / "input"
    incoming.mkdir(parents=True)
    (folder / "output").mkdir()
    sample = ET.Element("Sample", Id=folder.name if folder.name.isdecimal() else "9990001",
                        SN="SYNTHETIC", Date="2026-12-07", Time="16:05:32", Version="1.0")
    ET.SubElement(sample, "System", Type="Machine", Id="SYNTHETIC", Name="synthetic mill")
    inputs, outputs = ET.SubElement(sample, "Inputs"), ET.SubElement(sample, "Outputs")
    if idle:
        t = np.arange(9000) * .001
        rpm = np.interp(t, [0., 2., 2.5, 5., 5.5, 9.], [0., 0., 6000., 6000., 0., 0.])
        power = np.interp(t, [0., 2., 2.2, 2.6, 5., 5.2, 5.6, 9.], [0., 0., 800., 225., 200., -500., -60., 0.])
        lines = np.ones_like(t)
        xyz = speed = np.zeros((3, len(t)))
    else:
        with TemporaryDirectory() as tmp:
            _, nc, txt, csv = scope_files(tmp)
            (incoming / "O123.NC").write_bytes(nc.read_bytes())
            (incoming / "O123.txt").write_bytes(txt.read_bytes())
            samples = np.array([line.split(",")[1:8] for line in csv.read_text(encoding="utf-8").splitlines()
                                if line.startswith("<ChannelData>")], dtype=float)
        power, rpm, line, feed = samples[:, :4].T
        lines, xyz = line + 1, samples[:, 4:7].T
        speed = np.zeros_like(xyz)
        speed[0] = feed
        for kind, name in (("GCode", "O123.NC"), ("TXT", "O123.txt"), ("XML", "process_info.xml")):
            ET.SubElement(inputs, "Input", Path=name, DataType=kind,
                          Category="GCode" if kind == "GCode" else "ProcessInformation")
        (incoming / "process_info.xml").write_text(
            '<ProcessInfo><Part Material="6061铝"/><Program Main="O123.NC">O123.NC</Program>'
            '<CuttingSteps><CuttingStep ToolDiameter="10" ToolFlutes="3" ToolName="D10Z3"/>'
            '</CuttingSteps></ProcessInfo>', encoding="utf-8")
    labels = ET.SubElement(sample, "Labels")
    ET.SubElement(labels, "Label", Type="SampleType").text = "AFC2.0"

    def channel(i, name, kind, source, values):
        filename = f"slut0_ch{i}.spl"
        side = "input" if i in (1, 2, 3, 10) else "output"
        ET.SubElement(inputs if side == "input" else outputs, side.capitalize(),
                      Category="SampleData", DataType=kind, Name=name, Source=source,
                      SampleRate="1000", Path=filename)
        _write_spl(folder / side / filename, lines, values)

    for i, axis in enumerate("XYZ"):
        channel(i + 1, axis + "轴指令位置", "LinearPosition", "Axis/" + axis, xyz[i] * 100000)
        channel(i + 4, axis + "轴实际位置", "LinearPosition", "Axis/" + axis, xyz[i] * 100000)
        channel(i + 7, axis + "轴实际速度", "LinearSpeed", "Axis/" + axis, speed[i] * 1000)
    channel(10, "SP轴指令速度", "SpindleSpeed", "Axis/SP", rpm * 1000)
    channel(11, "SP轴实际速度", "SpindleSpeed", "Axis/SP", rpm * 1000)
    channel(12, "SP轴负载电流", "Current", "Axis/SP", np.zeros_like(rpm))
    channel(13, "主轴功率 G432", "Power", "Spindle", power)
    ET.ElementTree(sample).write(folder / "description.xml", encoding="utf-8", xml_declaration=True)
    return folder


def _json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def _event(order):
    return dict(event_id=f"event-{order}", order=order, machine_sn="SYNTHETIC", tool="D10Z3",
                material="6061铝", program="O123", parameter_group="F600S6000",
                part=f"P{order}", purpose="development", tool_session="T1")


def make_batch(folder):
    """Two independent no-load files, two fitting trials and a final cut under the same plan."""
    from verify_autonomous_spindle import POLICY, QUALITY, idle_files

    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    samples = {}
    with TemporaryDirectory() as tmp:
        for order, item in enumerate(idle_files(Path(tmp), first=1), 1):
            name = f"idle{order}"
            dest = folder / name
            dest.mkdir()
            samples[name] = dict(idle_role=item["role"], independent=True, order=order)
            with np.load(item["path"], allow_pickle=False) as data:
                # Scope exports without sample_period_s are 1000 Hz. Preserve the
                # original piecewise-linear waveform on that declared sample grid.
                t = np.arange(9000) * .001
                rpm = np.interp(t, data["time_s"], data["rpm_measured"])
                watts = np.interp(t, data["time_s"], data["measured_w"])
            with (dest / "idle.csv").open("x", encoding="utf-8") as stream:
                stream.write("<SmplInfo>,0,1000,\n<ChannelInfo>,0,0,G寄存器,0,X轴,432,\n"
                             "<ChannelInfo>,0,0,实际速度,0,SP轴,\n")
                for power, speed in zip(watts, rpm, strict=True):
                    stream.write(f"<ChannelData>,{power:.9g},{speed:.9g},\n")
    for order in (3, 4, 5):
        name = f"round{order - 2}"
        context, nc, txt, _ = scope_files(folder / name, power=500. + order)
        job = json.loads(context.read_text(encoding="utf-8"))
        job["tool"]["name"] = "D10Z3"
        job.update(machine=dict(model="synthetic mill", sn="SYNTHETIC"),
                   workpiece=dict(material="6061铝"), program_name="O123")
        context.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        txt.rename(nc.with_suffix(".txt"))
        samples[name] = dict(event=_event(order))
    _json(folder / "afc_raw.json", dict(mode="build", synthetic=True, task_id="raw-build",
          select_base_if_ready=True, machine_sn="SYNTHETIC", policy=POLICY, quality=QUALITY, samples=samples))
    return folder


def make_digital(folder):
    """One native directory with versioned metadata and all thirteen SPL channels."""
    folder = Path(folder)
    digital_fixture(folder / "9990001")
    _json(folder / "afc_raw.json", dict(mode="prepare", task_id="raw-digital", synthetic=True,
          machine_sn="SYNTHETIC", quality=dict(complete=True, healthy=True, aligned=True, no_alarm=True),
          samples={"9990001": dict(event=_event(1))}))
    return folder
