# 实盘日志自动检查，每周和回测比较

用户 2026-12-25 要求尽量少参与实盘的日常检查。做法分三步：实盘文件每天自己出一份日报；Claude 每天读，有异常才通知；每周把实盘和回测的差距拆开。
现在的状态：2026-12-30 起的实盘文件（微盘池 + GRU + 论文因子）带自检和日报。自检在 PTrade 上已通过；
日报 2026-12-30 第一次在真实交易里写进日志（当天没有下单）；发邮件和用真实日报做每周比较还没验证。

## 1. 日报

`trading/ptrade/runtime/live_report.py` 在实盘文件里（由构建脚本拼进去），北京时间：

| 时间 | 做什么 |
| --- | --- |
| 10:02 | 当天是交易日但没有完成下单，就马上发一份 |
| 15:02 | 记下当天成交、委托状态、收盘时的账户 |
| 18:00 | 发日报：下单、成交、自检结果、报错、下一个交易日的计划 |

日报是 `RQREPORT-BEGIN` 和 `RQREPORT-END` 之间的一段编码（压缩的 JSON）。能发邮件就发邮件，不能就写进日志（`live.report.daily.1/8=...`），
日志版永远不含持仓。

PTrade 的 `send_email` 只支持从 QQ 邮箱发，券商服务器要能连外网，国金开没开**未验证**，用 `trading/ptrade/probe_mail.py` 测。
收发设置不写进策略文件，只放在 PTrade 研究目录的 `rq_mail.json`，由用户自己建一次：

```json
{"from": "发件 QQ 邮箱", "code": "QQ 邮箱的 SMTP 授权码", "to": "收件邮箱", "positions": false}
```

- `code` 是授权码，不是邮箱密码。不要发给任何 agent，不要写进仓库、日志。
- `positions` 默认 `false`：邮件里只有总资产、现金、持仓只数，还有当天的委托和成交。`true` 时加上全部持仓，每周比较需要它。

## 2. 每天检查

```bash
python scripts/analysis/live_review.py daily 邮件正文或日志.txt --out runs/live/reports
```

只用到日报，不需要行情数据。退出码 2 表示要用户处理，0 表示正常。

- **要处理**：没下单、自检没过、委托被拒、收盘后没做出下一天的计划、候选池不完整、还在只打印模式。
- **记录**（只进每周总结）：没赶上竞价、有委托没全部成交、收盘快照和正式日线差超过 1%、报错后重试成功。
- 交易日当天没收到日报，本身就是异常。

## 3. 每周和回测比较

在台式机上跑，按 `docs/job-queue.md` 排队。先把数据更新到上周五：

```bash
rquant --universe main data sync --through <上周五>
rquant --universe main data sync-fundamentals --through <上周五>
rquant --universe main data build-qlib
rquant --universe main data sync-minutes --through <上周五>
rquant --universe main data build-paper-minutes
python scripts/analysis/minute_gru.py build
rquant --universe main factors build --factor-set jq240_paper_alpha
```

`sync-minutes` 不要加 `--start`：它写的索引只包含这次要的月份，缺了前面的月份，后面两步就看不到。已有的月份直接用缓存。
更新会改到大家共用的 `data/`，先确认队列里没有别的任务在用。再打分和比较：

```bash
python scripts/analysis/live_review.py score --start <开始> --end <结束> --out runs/live/scores.parquet
python scripts/analysis/live_review.py weekly --reports runs/live/reports --scores runs/live/scores.parquet \
  --history runs/walk-forward/poolsize-pool1-gru_paper-1000/predictions.parquet --out runs/live/weekly/<日期>
```

影子账户从实盘自己的持仓和现金出发，每天按回测规则、用 RQuant 自己算的分数、按开盘价成交。实盘减影子的日收益差拆成四项，加起来等于总差距：

| 项 | 含义 |
| --- | --- |
| 成交价 | 实际成交价和开盘价的差 |
| 没成交 | 没成交或没全部成交的委托，当天开盘到收盘错过（或躲过）的涨跌 |
| 费用 | 影子账户和实盘的佣金、印花税之差（按万 1、最低 5 元估算） |
| 持仓不同 | 剩下的：下单规模、留的现金、两边分数不同，以及以前没成交带来的持仓差 |

模型有没有变差看另外两个数：PTrade 计划的前 50 名和 RQuant 自己算的重合多少（低说明数据或分数对不上，不是模型的问题），
池内 Rank IC 最近 20 天平均在 2022 年以来历史里排第几（低于 10% 分位写成「明显偏弱」）。5 天的收益差大多是噪声，总结里同时给出全部天数的 t 值。

- 存取现金超过总资产 0.5% 会识别出来并去掉，影子账户从那天重新对齐。缺一天日报也会重新对齐。
- `score` 用现在实盘文件里的模型（GRU 和 jq240 + paper_alpha 的 LightGBM 各半，直接调用实盘文件的打分代码），行情用 Tushare 的。
  两个模型文件 `lgb_paper_<年份>.json` 和 `gru_minute_<年份>.json` 放在台式机的 `runs/live/models/`（GRU 太大，不进 git）。
  重训换了实盘模型以后，把新的两个文件也复制过去，`--year` 改成实盘文件里的模型年份。
  2026-12-30 核对：12-08 的分数和对账数据完全相同，12-01 至 12-08 每天 1000 只池内的前 50 名和 `poolsize-pool1-gru_paper-1000` 全部相同。
- PTrade 的分钟线和 Tushare 口径略有不同，前 50 名的重合正常在 80% 至 98%（2026-09-02 至 12-08 的 64 天），`weekly` 低于 76% 才提示。
