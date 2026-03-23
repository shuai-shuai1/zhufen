# Stage-A Cleanup (No Deletion Yet)

本阶段只做入口替换与停用标记，不直接删除文件。

## 新主入口

- `tcn_pos_all_precluster.py`：统一训练入口（`baseline` / `domain_adapt` / `two_stage`）
- `run_three_core_baselines.py`：论文核心三组对比的批处理入口

## Legacy 候选（暂保留）

- `mix_data_pos_all_air.py`
- `my_datastes_old.py`
- `model_test.py`

## Stage-B 删除前检查

1. 三种模式训练与评估可跑通
2. 论文对比结果已固化（日志、checkpoint、指标表）
3. README 与项目文档不再依赖 legacy 文件

