"""Synthetic three-file job and matching Scope data for offline checks."""
from pathlib import Path
import json


def scope_files(root, *, power=500., idle=200., rpm=6000., ramp=False):
    """One full command-domain round. All file paths are under the test directory."""
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    context, nc, process, scope = (root / name for name in ("context.json", "O123.nc", "info.txt", "scope.csv"))
    context.write_text(json.dumps(dict(tool=dict(diameter_mm=10, flutes=3),
                                       position_offset_mm=[1, 2, 3], measurement_line_offset=1)), encoding="utf-8")
    program = ["O123", "G0 X-20 Y0 Z0", f"S{rpm:g} M3", "G1 X0 F600",
               "G1 X4 F600", "G1 X8 F600", "G1 X12 F600", "M30"]
    nc.write_text("\n".join(program), encoding="utf-8")
    rows = ["index N ap ae F MRR s S G"]
    channels = ["<SmplInfo>,0,1000,", "<ChannelInfo>,0,0,G寄存器,0,X轴,432,",
                "<ChannelInfo>,0,0,实际速度,0,SP轴,", "<ChannelInfo>,0,0,程序行号,0,AX,",
                "<ChannelInfo>,0,0,实际进给,0,AX,",
                *(f"<ChannelInfo>,0,0,指令位置,0,{axis}轴," for axis in "XYZ")]
    for line, start, stop, width in ((4, -20, 0, 0), (5, 0, 4, 1), (6, 4, 8, 2), (7, 8, 12, 0)):
        for k in range(start * 10 + 1, stop * 10 + 1):
            rows.append(f"{len(rows)-1} {line} 1 {width} 600 {600*width} {20+k/10:.1f} {rpm:g} {program[line-1]}")
        for k in range(start * 100 + int(line != 4), stop * 100 + 1):
            value = power + (width - 1) * 50 if width else idle
            feed = 300 + k * 1.5 if ramp and line == 5 else 600
            channels.append(f"<ChannelData>,{value},{rpm},{line-1},{feed},{1+k/100:.2f},2,3,")
    process.write_text("\n".join(rows), encoding="utf-8")
    scope.write_text("\n".join(channels), encoding="utf-8")
    return context, nc, process, scope
