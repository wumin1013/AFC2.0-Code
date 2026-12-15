"""Locations of the 200C-2 research records in current and legacy datasets."""
import csv
from functools import cached_property
from pathlib import Path


def resolve_materials_root(workspace):
    workspace = Path(workspace).resolve()
    if workspace == Path("D:/双循环论文写作"):
        return workspace.parent / "数据资料/负载预测实验资料"
    return workspace / "数据资料/负载预测实验资料"


class ExperimentPaths:
    _FEATURE_BY_CODE = {"O": "外形", "C": "曲面", "M": "混合", "S": "斜面", "T": "台阶"}

    def __init__(self, root):
        root = Path(root)
        if (root / "负载预测实验资料/200C-2").is_dir():
            root = root / "负载预测实验资料"
        self.root = root
        machine = root if root.name == "200C-2" else root / "200C-2"
        shared = machine / "程序以及工艺信息文件"
        self._flat = shared.is_dir()
        if not self._flat:
            shared = machine / "设计案例共用"
        self.machine = machine if shared.is_dir() else None
        if self.machine is None:
            self.programs = root / "负载预测实验G代码及工件模型"
            self.processes = root / "工艺信息文件"
        else:
            self.programs = shared / "程序与工件模型"
            self.processes = shared / "工艺信息来源"

    @cached_property
    def _round_dirs(self):
        result = {}
        for folder in self.machine.glob("设计案例_*/R[0-9][0-9]"):
            path = folder if self._flat else folder / "实测数据"
            if not path.is_dir():
                continue
            number = int(folder.name[1:])
            if number in result:
                raise ValueError(f"R{number:02d} 实测目录重复：{result[number]}、{path}")
            result[number] = path
        return result

    def round_measurements(self, number):
        if self.machine is None:
            return self.root / "实际加工采样数据" / f"第{number}轮加工"
        if number not in self._round_dirs:
            raise FileNotFoundError(f"{self.machine} 缺少 R{number:02d} 实测目录")
        return self._round_dirs[number]

    @cached_property
    def _round_mapping(self):
        from .measurement import detect_encoding

        mapping = self.programs / "90轮G代码映射.csv"
        result = {}
        with mapping.open(encoding=detect_encoding(mapping), newline="") as stream:
            for row in csv.DictReader(stream):
                number = int(row["轮次"].removeprefix("R"))
                feature = self._FEATURE_BY_CODE[row["工况代码"][0]]
                key = (number, feature)
                if key in result:
                    raise ValueError(f"{mapping} 存在重复的轮次工序：R{number:02d} {feature}")
                result[key] = row
        return result

    def round_case_files(self, number, feature, combination, program_name):
        if self._flat:
            feature = "混合" if feature == "混合路径" else feature
            row = self._round_mapping[(number, feature)]
            if row["组合"] != combination or row["NC文件"] != program_name:
                raise ValueError(f"R{number:02d} {feature} 的组合或程序名与映射表不符")
            group = row["NC文件夹"]
            nc = self.programs / group / program_name
            process_group = f'{group}_F{row["进给速度"]}S{row["主轴转速"]}'
            trace = self.processes / process_group / feature / (nc.stem + "_工艺信息文件.txt")
            return nc, trace

        folders = {"混合": "混合路径", "斜面": "斜面" + combination[:2], "台阶": "台阶" + combination[2:]}
        case = self.round_measurements(number).parent / folders.get(feature, feature)
        nc = case / program_name
        return nc, nc.with_name(nc.stem + "_工艺信息文件.txt")

    def idle_dir(self, batch="20260721"):
        if self.machine is not None:
            return self.machine / "主轴空载" / batch / "实测数据"
        legacy = self.root / "空载数据采集"
        return legacy if batch == "20260721" else legacy / f"200C-2空载{batch}数据采集"

    def o1203_measurements(self):
        if self.machine is not None:
            return sorted(self.machine.glob("A刀_6061/O1203_*/实测数据/*.csv"))
        raw = self.root / "实际加工采样数据"
        folder = raw / "O1203_200C2"
        if not folder.is_dir():
            folder = raw / "O1203"
        return sorted(folder.glob("*.csv"))

    def inspection_csvs(self):
        if self.machine is not None:
            paths = set(self.machine.glob("**/实测数据/*.csv"))
            if self._flat:
                paths.update(path for folder in self._round_dirs.values() for path in folder.glob("*.csv"))
            return sorted(paths)
        folders = [p for p in (self.root / "实际加工采样数据", self.root / "空载数据采集") if p.is_dir()]
        return sorted(p for folder in (folders or [self.root]) for p in folder.rglob("*.csv"))
