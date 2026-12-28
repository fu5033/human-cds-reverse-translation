# 变更记录

本项目使用 `MAJOR.MINOR.PATCH` 版本号；规则见 [README 的版本规则](README.md#版本规则)。

## Unreleased

- 澄清 NLL 与 PPL 的等价关系，以及与 PNAS/ReverTra 进化相关分析的边界。
- 增加 AA-CNN/TCN 英文交接文档及固定基线的证据状态说明。
- 将主实验报告翻译为英文并设为默认版本，同时保留中文报告副本。

## 1.0.0 — 2026-12-28

- 首次整理公开的人类天然 CDS 逆翻译基准报告。
- 发布 BiLSTM + 四头局部自注意力模型、训练配置和评估代码快照。
- 记录与 CodonTransformer、ReverTra（人类适配）和 GEMORNA 的四模型历史留出集比较。
- 发布三项主指标及机器可读 CSV；原始数据、锁定拆分、模型权重和冻结评估配方不包含在仓库中。
