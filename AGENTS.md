# AGENTS.md

Codex 等 coding agent 会自动读取本文件；Claude Code 通过 `CLAUDE.md` 读它。两者遵守同一套规则。

## 开始任务前读

1. `.claude/rules/` 下的全部文件：用户的长期规则（研究口径、实盘安全、沟通、机器和 git）。
   Claude Code 会自动加载它们；Codex 等其他 agent 要自己读。和其他文档冲突时以这些规则为准。
2. `docs/PROJECT_STATUS.md`：现在做到哪了（默认设置、回测结论、实盘状态、打开的 PR）。
   任务改变了其中任何一项时，在同一个 PR 里更新它。
3. `agent.md`：完整的工程规则（目录职责、数据和研究契约、验证层级、安全边界）。

最要紧的一条：没有用户明确确认，不下真实订单，不改 `LIVE_DRY_RUN`，不改 `live/`、`trading/` 下的文件。

## 怎么跑

- 环境：Python 3.11 的 `rquant` Conda 环境（`conda activate rquant`），检查方法见 `agent.md` 第 2 节。
- 提交前检查（CI 一样）：`python -m ruff check src tests` 和 `python -m pytest -q`。Claude Code 里用 `/pr-check`。
- 回测：只在用户的 Windows 台式机上跑。固定口径的命令在 `.claude/commands/backtest-main.md`（Claude Code 里是
  `/backtest-main <因子集>`），其他 agent 照着里面的命令执行。
- 黑武士上跑得久或占内存的任务（训练、因子构建、多种子回测）排进任务队列，不直接在会话里起进程：`docs/job-queue.md`。
- 新文件放哪里按 `docs/file-layout.md`。一切都放在项目根目录里；git worktree 只建在 `.claude/worktrees/<名字>/`，
  不得建在 `..\RQuant2.0-<名字>` 等项目根目录外的位置。
- 新增因子集：按 `docs/adding-factor-sets.md` 做。
- 实盘文件的构建和对账：`trading/ptrade/README.md`。
