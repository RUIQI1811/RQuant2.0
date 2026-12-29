---
description: 按项目固定口径（沪深主板 main、LGB 1d、2015 年起、top50 每天换 5）回测一个因子集，并和 jq240 基线比
argument-hint: <factor-set> [--through YYYY-MM-DD]
---

用项目的固定研究口径回测因子集 `$ARGUMENTS`（第一个词是因子集名，可选 `--through YYYY-MM-DD`）。
口径来自 `.claude/rules/research-defaults.md`，不要改动其中任何一项；用户另外指定的除外，并在结果里写明哪项不同。

## 1. 先确认能不能跑

- 只有用户的 Windows 台式机（`F:\项目\RQuant2.0`，`rquant` 环境）有 Tushare token 和本地数据。在云端容器或 Mac 上，
  不要运行下面的 `rquant` 命令，只把第 2、3 步的完整命令写给用户。
- 确认因子集名存在：`rquant factors catalog --factor-set <名字>`。
- 确认 `src/rquant/workflow/workflows/lgb.yaml` 里是 `num_threads: 16`（同一批对比不能混 8 线程和 16 线程）。
- 确认 `data/factors-main/<名字>/manifest.json` 存在，且实现指纹是当前代码的（做法见 `agent.md` 第 6 节）；
  不是就先 `rquant --universe main factors build/validate --factor-set <名字>`，这会替换整个因子库目录，先告诉用户。
- `--through` 没给时用最近一次数据同步的日期（现在是 2026-12-08），和基线 run 保持一致。

## 2. 训练和回测

```powershell
rquant --universe main walk-forward --model lgb --horizon 1d --factor-set <名字> --first-year 2015 --through <日期> --resume
rquant --universe main report <RUN_ID> --topk 50 --n-drop 5 --rebalance-days 1
```

- walk-forward 用任务队列跑（`docs/job-queue.md`），断了会从做完的年份接着跑；`<RUN_ID>` 在任务的 `log.txt` 里。
- `<RUN_ID>` 是 walk-forward 的 stdout 里 `run_directory` 的最后一段。先看 `runs/walk-forward/<RUN_ID>/run.json` 的
  `status` 是 `complete` 再跑 report。
- `report` 会覆盖原 run 目录。要换别的组合参数，先复制目录（如 `<RUN_ID>-top30-drop3`）再对副本跑。

## 3. 和 jq240 基线比

基线：jq240，同口径，`20261211T224640Z-f1f25484`（2015 年以后 33.9%/1.06/-42.2%，2020 年以后 26.1%/0.90，
2022 年以后 21.1%/0.75/-38.2%）。数据日期不同就先用同样的 `--through` 重跑 jq240 当基线。

```powershell
python scripts/analysis/window_metrics.py runs 2015-01-01 jq240=20261211T224640Z-f1f25484 <名字>=<RUN_ID>
python scripts/analysis/window_metrics.py runs 2020-01-01 jq240=20261211T224640Z-f1f25484 <名字>=<RUN_ID>
python scripts/analysis/window_metrics.py runs 2022-01-01 jq240=20261211T224640Z-f1f25484 <名字>=<RUN_ID>
python scripts/analysis/bootstrap_metrics.py runs 2020-01-01 jq240=20261211T224640Z-f1f25484 <名字>=<RUN_ID>
python scripts/analysis/bootstrap_metrics.py runs 2022-01-01 jq240=20261211T224640Z-f1f25484 <名字>=<RUN_ID>
```

`bootstrap_metrics.py` 把每日收益按 20 天一段成对重抽 5000 次，给出年化、Sharpe、最大回撤、最差 5% 日子平均亏损的 95% 区间，
以及减去第一个 run 的差的区间（几秒钟）。

## 4. 报告

- 主要看 2020 年以后；2022 年以后是干净样本外。每个窗口给年化、Sharpe、最大回撤，写清楚口径和两个 run id。
- Sharpe 的标准误约 ±0.45，差距不到这个量级就说「在噪声内」，不要说成提升。
  差的 95% 区间（`bootstrap_metrics.py`）含 0 也一样；报告里写出 2020 年以后的区间。
- 默认不加微盘池（最小 300 只）对比，用户要求才加。
- 结论有用的话，按 `AGENTS.md` 在同一个 PR 里更新 `docs/PROJECT_STATUS.md`。
