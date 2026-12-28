# 人类天然 CDS 逆翻译基准

**Human Native-CDS Reverse Translation Benchmark**

本项目研究：已知蛋白质氨基酸序列时，模型能够恢复多少人类参考 CDS 中天然使用的同义密码子信息？项目实现并评估了 BiLSTM + 四头局部自注意力模型，并在统一的人类 CDS 留出集上与 CodonTransformer、ReverTra（人类适配）和 GEMORNA 比较。

## 项目做什么

蛋白质序列确定后，同义密码子仍有多种选择。本基准将逆翻译视为信息恢复问题：只给模型氨基酸序列，衡量其能否恢复参考 CDS 的逐位密码子选择、同义密码子总体分布，以及对真实密码子的概率判断。

这不是以提高表达量或设计最优 mRNA 为目标的密码子优化项目，也没有测量表达、抗原呈递或免疫原性。主协议不向模型提供天然密码子前缀；自回归对照按各自独立生成的前缀计算部署概率。

## 当前基准

- **数据面板：** 人类 RefSeq GRCh38.p14；按基因约 90% 开发、10% 留出，完整筛选和拆分方法见[英文实验报告（主版本）](docs/human-cds-reverse-translation-benchmark.md)或[中文报告](docs/human-cds-reverse-translation-benchmark.zh.md)。
- **留出集规模：** 1,931 个基因、4,755 条 CDS、2,812,139 个非终止密码子位点。
- **模型：** BiLSTM + 四头局部自注意力、CodonTransformer、ReverTra（人类适配）和 GEMORNA。
- **主指标：** 逆翻译微准确率（越高越好）、按氨基酸位点加权 JSD（越低越好）、部署 NLL（越低越好）。严格定义和各模型结果见报告及[完整精度 CSV](docs/human-cds-reverse-translation-benchmark.csv)。

### 四模型留出集对比

| 模型 | 逆翻译微准确率 ↑ | 加权 JSD ↓（bit） | 部署 NLL ↓（nat/位点） |
|---|---:|---:|---:|
| **BiLSTM + 四头自注意力（本模型）** | **55.2426%** | **0.021079** | **0.983655** |
| CodonTransformer | 48.5877% | 0.100754 | 1.306167 |
| ReverTra（人类适配） | 48.4172% | 0.062431 | 1.252619 |
| GEMORNA（同义约束独立 greedy） | 43.4885% | 0.079904 | 1.398818 |

**指标口径与 PNAS 关系：** 逆翻译准确率衡量逐位硬输出命中；加权 JSD 衡量一阶同义密码子频率差异；NLL 衡量天然密码子获得的概率评分，`PPL=exp(NLL)` 是同一评分的另一种表示，不是独立的第四项主指标。PNAS 的 ReverTra 研究还按表达水平分析准确率和 PPL，并将结果用于讨论进化相关的密码子模式；本项目当前没有进行表达、保守度或直系同源分层，因此不把现有分数解释为已经验证的进化预测能力。

**当前结果的优势：** 本模型在这三项主指标上都取得本次比较中的最佳值。相较于该指标上最强的外部对照，准确率高 **6.6550 个百分点**（CodonTransformer），加权 JSD 低 **0.041352 bit**、部署 NLL 低 **0.268964 nat/位点**（后两项均相较 ReverTra）。数值来自本项目在同一历史留出面板上的实测，不是论文原始分数。

**解释边界：** 这说明当前模型配置在本报告规定的数据和推理协议下领先，不等于已证明在任意数据集、陌生同源家族或相同训练预算下都优于其他架构。该留出集曾用于项目历史实验观察，不是新封存盲测集；外部模型的预训练、宿主适配和概率条件也不完全相同。完整限制见[实验报告](docs/human-cds-reverse-translation-benchmark.md)。

## 文件入口

- [English benchmark report (primary)](docs/human-cds-reverse-translation-benchmark.md)：研究背景、数据协议、指标定义、比较结果、局限和计划。
- [中文实验报告](docs/human-cds-reverse-translation-benchmark.zh.md)：英文主报告的中文版本。
- [机器可读结果](docs/human-cds-reverse-translation-benchmark.csv)：四模型主结果的未舍入数值。
- [AA-CNN/TCN 英文交接文档](docs/AA-CNN-TCN-handoff.en.md)：固定大肠杆菌基线、证据状态和 PNAS/ReverTra 指标边界。
- [模型结构](cds_audit/sequence_model.py)、[训练入口](cds_audit/__main__.py)、[冻结评估器](cds_audit/v3_eval.py)。
- [训练配置](configs/v3-protein-context.yaml)、[依赖清单](requirements.txt)。
- [当前版本](VERSION)、[版本变更记录](CHANGELOG.md)。

## 运行入口

```bash
python -m pip install -r requirements.txt
python -m cds_audit --help
python -m cds_audit.v3_eval --help
```

配置默认使用种子 `2026`；报告中的第二个随机种子模型通过训练入口传入 `--seed 2027`。训练和评估需要对应的 RefSeq CDS 文件及锁定拆分清单；历史评估还需要冻结配方和模型检查点。外部对照也需要各自的权重、代码或预测缓存。由于这些大文件和实验输入没有随仓库发布，克隆后不能直接复算报告中的历史结果；详情见报告的“代码、结果与复现材料”部分。

## 版本规则

当前基准记为 **1.0.0**，代表首个公开的报告、代码快照和四模型结果。`VERSION` 是仓库当前内容版本，`CHANGELOG.md` 记录每次变化；正式发布时建议使用对应的 Git 标签，例如 `v1.0.0`。

版本采用 `MAJOR.MINOR.PATCH`：

- **PATCH**：修正文档、链接或不改变数据、协议和报告数值的实现问题。
- **MINOR**：在保留原有基准定义的前提下增加模型、消融或同协议结果；保留旧结果并清楚标记新增版本。
- **MAJOR**：改变参考数据版本、拆分、天然前缀规则或主指标定义等会破坏直接可比性的协议。

若代码修正导致已报告数值变化，必须在变更记录中说明影响并重新标记结果版本，不能静默覆盖旧结果。
