# 实盘安全（硬规则）

实盘在国金证券 PTrade 上，用真钱。现在跑的是哪个策略、参数和历史见 `docs/PROJECT_STATUS.md` 第 5 节和 `trading/ptrade/README.md`。

- 没有用户在当前任务里明确确认，任何 agent 都不能下真实订单，也不能改任何文件里的 `LIVE_DRY_RUN`。
- 仓库里的生成文件（`trading/ptrade/generated/`）保持 `LIVE_DRY_RUN = True`。交给用户粘贴进 PTrade 的文件放在 Windows 的
  `F:\项目\RQuant2.0\live\current\`，按用户 2026-11-17 的要求直接改成 `LIVE_DRY_RUN = False`；`live/` 不进 git。
- 改 `live/` 或 `trading/` 下的文件前，`.claude/hooks/protect_live.py` 会让 Claude Code 停下来问用户；
  Codex 等其他 agent 没有这个 hook，改这两个目录前同样要先问用户。
- 换实盘策略或模型前，先做研究模块对账（parity：候选池和 top50 与回测逐只核对），通过后才交给用户。
- 账号、资金账号、持仓明细、token 不写进仓库、日志或回复。
