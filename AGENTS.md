# AFC2.0-Code 开发与验证

在本工作区补读 `../../AGENTS.md`。仅在用户明确发出“执行最新需求”或继续该次审批时，先完整读取 [最新需求审批](docs/最新需求审批.md) 和 `docs/CURRENT_REQUIREMENT.md`。先只读调查并提交计划。四阶段的“批准修改”“批准范围变更”“批准提交”按原词与范围执行，批准提交含默认推送。普通问题、常规开发、核查和规则维护按当次授权办理。

## 从实际入口定位

| 工作 | 文件与边界 |
| --- | --- |
| 正式主轴功率预测 | `python scripts/predict_spindle_power.py --context 工况.json --nc 程序.NC --process 工艺.txt --output 结果.json`。核验正式发布清单后调用包内 `predict_local`。案例配对、评分、绘图复用该入口。更换正式模型同步更新版本和校验依据，并跑已知案例 |
| 研究、训练与推理 | `src/spindle_power/load_prediction/` 负责样本、训练、九折与研究验证。`src/spindle_power/spindle_runtime/` 负责模型包加载与全行程推理 |
| 区间、理想值和 RG | `src/interval_analysis/`。图形界面查 `src/interval_analysis/main.py`，静默入口查同包的 `interval_main.py` 与 `interval_tool.main`。跨功能工艺路径在 `src/afc_common/` |
| 发包与版本 | 仅用户要求发包时构建。发包、变更构建方式或发布版本前读 [发布验收](docs/发布验收.md)。唯一版本源为 `src/interval_analysis/release_metadata.py` 的 `RELEASE_VERSION`。分别核实源码版本、实际构建和已交付文件 |

- 运行、测试、构建前先 `conda activate AFC`，再用 `python`。新论文先复用现有模块。独立功能在 `src/` 按用途建包，同一功能的训练、推理及入口归在一起。
- 张量接口由机枢处理实测 CSV、对齐、稳态资格、标签和训练验证张量，云端计算只接收张量。AFO 本地选择一个 `.pt`，软件内置 `afc.spindle_package.2` 兼容加载器、业务文件解析、位置恢复、区间与 RG 功能。

## 文件归属

- 用 `pathlib` 从源码位置定位项目根目录，显式路径由调用方传入。`D:\数据资料` 等外部原始资料通过配置指定。`config/` 为本机配置，`profiles/` 为正式案例，派生缓存放 `profiles/cache/`。
- Git 收录源码、入口、依赖、必要说明和 `data/sample/` 静态样例。文档放 `docs/`，离线历史源码在 `archive/`。权重、原始实测、训练和发布产物、本机配置与缓存留在仓库版本管理之外。
- 实验按 `data/paper<N>/` 分批，负载预测服务默认 `data/paper1/service/`。源码桌面运行状态、默认导出、启动错误日志在 `data/runtime/`，发布版默认导出和错误日志在 EXE 同目录。迁移批次按相对路径逐文件复核 SHA-256 并保留本地清单。

## 行为验收与提交

- 对照现有改动确认范围。先复用 `tests/` 和 `scripts/verification/`。新功能覆盖新增行为，修复缺陷增加回归用例。只授权验证时复用已有测试或在库外跑临时案例。审批任务的测试文件及用例须列入计划。
- 替换实现时比较相同输入的输出，更新入口和引用，核验后移出旧实现，以 Git 或本地归档追溯。报告实际命令、结果和影响使用的差异。
- 提交或推送前复查本次差异、`origin` 对应 `AFC2.0-Code` 和目标分支。提交标题与正文用简体中文，提交前检查。技术名可保留原文，用户给出完整提交信息时照用。提交、推送、PR、合并和部署按相应授权执行。
