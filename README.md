# industrial-ts-anomaly-detection

工业多变量时间序列异常检测与故障诊断：传统基线、轻量 Transformer、传感器分支融合及开放集拒识。

本项目与此前 CPU/天研、推荐算法及数据恢复实验独立。验收依据为本目录的任务书（3页）及课件（23页）；原 GPT 方案保留不改，不将其建议误写成教师强制要求。

## 仓库收录范围

仓库默认只收录源码、配置、测试、依赖说明与研究文档。原始数据ZIP、处理后数据、模型/分数/图表等运行产物、虚拟环境、密钥文件和本地课程资料均由 `.gitignore` 排除，仍保留在本机，不会因为改名而删除。

复现完整实验前，须自行取得获授权的 `MultiphaseFlowFacilitydataset.zip` 并放在项目根目录，然后运行数据预处理。仓库不附该数据包，因此仅克隆代码并不具备运行全部真实数据测试的条件。日志中的大证据位于本地 `artifacts/` 和 `runs/`，默认不随源码提交；不是已公开完整模型/结果档案的声明。

## 当前实施范围

2026-12-10 开始：已开展CMFF数据审计、隔离划分、基础算法、标注预算、多分类、23/24变量消融、GPU时序预测/残差改进、分支检测与开放集拒识的开发验证。最终测试未用于模型评价，LLM诊断及正式报告尚未实施，不冒称全部课程设计完成。实际结果与纠错见 [研究日志](研究日志.md)，覆盖情况见 [评分清单](评分覆盖清单.md)。

- **基础项**：预处理15%、有监督20%、两个无监督40%、实验分析20%、报告5%。
- **扩展项**：特征/长尾对照、故障多分类、轻量时序模型；LLM智能体及开放集按验证价值推进。额外加分合计最多5分，由教师认定，不能累加承诺。
- **禁止项**：不运行、移植或调用包内 CVA 检测实现。只读取实验数据、故障演化元数据与原文时间表。
- **提交**：2026-12-31 23:59；PDF与完整工程合为ZIP，列全组学号姓名及分工，按任务书命名。

## 数据与实验协议

实际 MAT 只有24个过程变量，没有独立两个设定值字段。因此取消原建议中不能直接实现的“24 vs 26维”对照，不以实际流量冒充设定值。可后续研究原文允许的23/24变量对照，尤其第24变量对Fault6的作用。

主标签：随包论文 PDF 第6–7页表4–9的故障起止秒数，采用1起始、两端包含。`EvoFault*`是操纵程度/演化记录，不是统一二值标签；它只生成另一套敏感性标签，绝不输入模型。两者差异逐秒保存，不能按测试成绩选择有利标注。

冻结协议见 [protocol_v1.json](configs/protocol_v1.json)：

- 正常T1训练、T2验证校准、T3最终测试。
- 每类故障第1个实验运行用于开发：中间连续块验证，两侧训练，边界留120秒隔离。Fault5例外按已知两次故障划分：第一事件供训练，第二事件供验证，具体比例提前固定。
- 故障其余完整运行全部留作最终测试，批次不与训练/验证重合。
- 内部故障验证与训练仍来自同一次采集，不视为独立运行；隔离不能消除所有时间相关性。独立批次最终测试用于检验泛化。
- 每段统一舍弃开头120秒作为上下文预热；窗口与滚动统计不跨分段。
- PCA/LOF只用T1拟合及标准化，阈值只用正常T2的99%分位数。只用正常数据拟合是正常参考/单类设定，按课程无监督方法组报告，透明说明正常样本选择信息。
- XGBoost训练可用已标注故障，阈值固定0.5；比较原始24维和因果144维特征，以及有无训练类别比权重，三随机种子共享一个划分。
- 原始样本重复、负值、瞬态不自动删除；不根据测试分布做清洗、选列或归一化。
- **当前只报告开发集成绩**。之后预先固定 Transformer、多分类、长尾与智能体对照，再最终评价测试集；不得根据测试成绩继续选参。

## 本地执行

为避免影响现有项目，本次 `.venv` 复用本机基础科学包、仅在项目环境安装 CPU XGBoost；这不是完全隔离的分发环境。`runs/.../environment.json`记录实测版本。完整迁移可用干净环境安装 `requirements.txt`。

```bash
cd industrial-ts-anomaly-detection
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install xgboost-cpu==3.0.5 threadpoolctl==3.5.0
.venv/bin/python -m industrial_ad.data
.venv/bin/python -m pytest -q tests
.venv/bin/python -m industrial_ad.run_baselines
.venv/bin/python -m industrial_ad.audit_baselines
.venv/bin/python -m industrial_ad.plot_validation
.venv/bin/python -m industrial_ad.run_extensions
.venv/bin/python -m industrial_ad.audit_extensions
.venv/bin/python -m industrial_ad.plot_extensions
.venv/bin/python -m industrial_ad.run_sensor_ablation
.venv/bin/python -m industrial_ad.run_branch_fusion
.venv/bin/python -m industrial_ad.run_open_set
.venv/bin/python -m industrial_ad.plot_data
```

产物默认写入 `artifacts/data_v1/` 与 `runs/baseline_v2/`，若已存在将拒绝覆盖。`baseline_v1` 为线程控制库过旧的试运行，保留排错记录、不使用其CPU耗时作结论。重新研究应使用新的输出路径；协议/源文件哈希保存在清单中。数据审计可查看测试数据的完整性与标注元数据，但训练入口不读取测试样本做预测。

## GPU时序与本轮审计

`.venv-gpu`基于本机已有`rknn`环境建立，只复用其PyTorch 2.4.0+cu121/NumPy安装，本项目单独安装threadpoolctl，不修改`rknn`。分析仍用原`.venv`的固定sklearn版本。干净迁移参考`requirements-gpu.txt`，具体CUDA轮子/驱动匹配需按目标机器处理，不保证跨软件版本逐位一致。

```bash
# 本机复用已有CUDA依赖；没有此路径的其他机器不能原样照抄。
/home/robin/anaconda3/envs/rknn/bin/python -m venv --system-site-packages .venv-gpu
.venv-gpu/bin/python -m pip install threadpoolctl==3.5.0
.venv-gpu/bin/python -m industrial_ad.train_temporal
.venv/bin/python -m industrial_ad.analyze_temporal
.venv-gpu/bin/python -m industrial_ad.train_residual
.venv/bin/python -m industrial_ad.analyze_temporal --run runs/residual_v1
.venv-gpu/bin/python -m industrial_ad.audit_temporal_gpu
.venv-gpu/bin/python -m industrial_ad.audit_temporal_gpu --run runs/residual_v1
.venv/bin/python -m industrial_ad.audit_research_cpu
.venv/bin/python -m industrial_ad.plot_research
.venv/bin/python -m pytest -q tests
```

时序协议：`configs/temporal_v1.json`、`configs/residual_v1.json`。T1正常训练、过去窗口预测下一点；T2正常既用于早停/窗口选择又用于阈值校准，不能把其约1%拟合FPR当成独立泛化证明。所有方法对齐到相同16947个开发目标点，无事件级point adjustment。GPU模型与CPU基线计时边界/硬件不同，不混排成纯算法加速排名。

阶段证据：`runs/temporal_v1/`、`runs/residual_v1/`、`runs/sensor_v1/`、`runs/branch_v1/`、`runs/open_set_v1/`。原始开发时序/相关图在`runs/data_figures_v1/`；新研究4图首选`runs/research_figures_v2/`（修正开放集图例遮挡并注明误差棒，v1保留）。最终测试仍未预测。

开放集约定：99表示“未知”，不是识别出Fault6名称；Fault6所有训练片段（包括正常段）都从此实验训练/拒识阈值选择中排除。该类已出现在其他开发研究中，因此不是整个研究过程的完全盲测，也不能外推为任意未知故障都能发现。

## 资料

- 原始数据及文献在教师提供ZIP内，保留不动；包内许可证允许附条件再分发，若打包原数据/原软件需附原许可证。本工程不复制其CVA实现。
- 数据论文：Ruiz-Cárcel 等，Statistical process monitoring of a multiphase flow facility，Control Engineering Practice 42 (2015), 74–88，DOI: 10.1016/j.conengprac.2015.04.012。
- [LOF novelty模式说明](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.LocalOutlierFactor.html)：新样本用 `score_samples`，统一取负为越大越异常，不用训练集的 `negative_outlier_factor_` 冒充新样本分数。
- [XGBoost安装说明](https://xgboost.readthedocs.io/en/stable/install.html)：CPU方法使用CPU精简包，不占用GPU训练。
- [本机PyTorch版本的复现说明](https://github.com/pytorch/pytorch/blob/v2.4.0/docs/source/notes/randomness.rst)：本轮固定随机源、确定性选项，关闭TF32/Flash SDP，不承诺跨版本/设备完全一致。
