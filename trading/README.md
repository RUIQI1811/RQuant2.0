# 实盘交易代码（国金证券）

本目录放要粘贴进券商客户端运行的策略文件和生成它们的脚本。它们不属于 `rquant` 包。

| 目录 | 内容 | 状态 |
| --- | --- | --- |
| `ptrade/` | PTrade 策略（跑在券商服务器上）。现在实盘用的是微盘池 + GRU + 论文因子版（2026-12-30 起）：沪深主板能交易的最小 1000 只里，按 GRU 和 jq240 + paper_alpha 各半的分数选 top50，每天最多换 5 只。它由 `ptrade/build_microcap_paper.py` 生成，文件约 10 MB，不进 git。说明见 `ptrade/README.md` 最后一节。 | **在用** |
| `qmt/` | QMT 内置 Python 策略，以及 PTrade 也要用的公共部分。说明见 `qmt/README.md`。 | QMT 本身从 2026-11-13 起不再使用 |

## `qmt/` 里 PTrade 也在用的部分

PTrade 策略不是单独写的，而是和 QMT 共用同一套代码拼出来的，所以 `qmt/` 不能删：

- `qmt/build_jq240.py`：把 jq240 的参考实现和各个运行时拼成单文件的函数；`ptrade/build_main_blend.py` 调用它（它自己不再写文件）。
- `qmt/export_model.py` 和 `qmt/models/`：从 walk-forward run 导出 LightGBM 模型，PTrade 打分用的模型就在这里。
- `qmt/runtime/lgb_numpy.py`（numpy 版 LightGBM 打分）、`compat.py`、`paper.py`（TopkDropout 决策）、
  `paper_shell.py` 和 `live_shell.py` 里的下单规模函数（构建时逐个函数取出，两边下单规模是同一份代码）。

只给 QMT 用的是 `qmt/jq240_field_map.py`、`qmt/runtime/qmt_inputs.py`、`parity_shell.py`（测试还用它们造模拟行情）。
QMT 的生成文件和探测脚本 2026-12-21 已删除，需要时从 git 历史 `147851d` 取回。

## 规则

- `generated/` 下的文件由构建脚本生成，不要手改；改 `runtime/` 后重新运行构建脚本：

  ```powershell
  python trading/ptrade/build_microcap_paper.py   # 现在的实盘版和它的对账文件，不进 git
  python trading/ptrade/build_main_blend.py       # 上一版（微盘池 300 只 + 合并分）和它的对账文件，在 git 里
  ```

  第一个命令要先有 `ptrade/models/gru_minute_2026.json`（不进 git，在台式机上用 `ptrade/export_gru.py` 导出）。

- 仓库里的生成文件一律 `LIVE_DRY_RUN = True`。交给用户实盘用的文件（`False`）放在本地 `live/current/`，不进 git。
- 没有用户明确确认，任何 agent 都不能下真实订单或改实盘文件的 `LIVE_DRY_RUN`。
- 账号、密码、资金账号只在券商客户端里填，不写进本仓库。
