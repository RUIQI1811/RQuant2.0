# 机器和 git

- **重任务只在用户的 Windows 台式机上跑**：项目在 `F:\项目\RQuant2.0`（9950X3D、64 GB 内存、RTX 5070 Ti），`rquant` Conda 环境。
  旧笔记本已停用，Mac 只用来讨论和审阅。文档里的 `D:\自己瞎搞\RQuant2.0` 指旧机器。
- 没有 Tushare token 和本地数据时（云端容器、Mac），不运行 `rquant data ...`、`rquant factors build/validate`、
  `rquant walk-forward`、`rquant report`，只在 PR 里写清楚命令。
- 跑得久或占内存的任务用 `scripts/ops/job_queue.py` 排队（`docs/job-queue.md`），不从 Claude 会话里直接起进程：Claude 应用一关，
  会话里起的进程就没了，几个大任务同时跑也会把内存用光。队列还没装的机器除外。
- 两个 RD-Agent 任务不要同时在一个 WSL 里跑（单个回测就接近 32 GB）。
- git worktree 只建在 `.claude/worktrees/<名字>/`，不在 `F:\项目` 下另建 `RQuant2.0-*`；新文件放哪里见 `docs/file-layout.md`。
  `.claude/hooks/worktree_location.py` 会拦下建在别处的 `git worktree add`。
- 只在新分支上改，开 draft PR 给用户审阅；不推送 `main`，不合并 PR，不改写已有分支历史。
- 提交前在 Python 3.11 下通过 `python -m ruff check src tests` 和 `python -m pytest -q`（CI 同样检查），用 `/pr-check`。
- 任务改变了 `docs/PROJECT_STATUS.md` 里的任何一项时，在同一个 PR 里更新它。
