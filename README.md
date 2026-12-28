# 人类 CDS 逆翻译基准

本仓库发布人类参考 CDS 逆翻译实验报告、BiLSTM + 四头自注意力实现及四模型基准结果。

- [完整实验报告](docs/human-cds-reverse-translation-benchmark.md)
- [未舍入的主结果 CSV](docs/human-cds-reverse-translation-benchmark.csv)
- [模型结构](cds_audit/sequence_model.py)、[训练入口](cds_audit/__main__.py)、[冻结评估器](cds_audit/v3_eval.py)
- [V3 训练配置](configs/v3-protein-context.yaml)、[Python 依赖](requirements.txt)

## 代码入口

安装核心依赖并查看命令参数：

```bash
python -m pip install -r requirements.txt
python -m cds_audit --help
python -m cds_audit.v3_eval --help
```

配置文件默认使用种子 `2026`；复现实验报告中的第二个随机种子模型时，通过训练入口传入 `--seed 2027`。

训练和评估入口要求提供 RefSeq CDS 文件及与本实验一致的锁定拆分清单；冻结评估还要求相应模型检查点和评估配方。ReverTra、CodonTransformer、GEMORNA 的运行还可能需要各自的代码、权重和额外依赖。

## 复现范围

仓库不分发原始 CDS、拆分清单、检查点、冻结评估配方或外部模型缓存。因此，报告结果是已完成实验的记录；仅克隆本仓库不能独立重建报告中的历史留出集结果。数据版本、评估协议、指标定义及局限详见实验报告。
