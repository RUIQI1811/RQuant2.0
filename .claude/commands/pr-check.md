---
description: 提交或开 PR 前跑 CI 同样的检查（ruff + pytest），并核对分支和 PROJECT_STATUS
---

提交前做和 CI（`.github/workflows/tests.yml`）一样的检查：

1. 确认不在 `main` 上：`git branch --show-current`。在 `main` 上就先建新分支，不要往 `main` 提交或推送。
2. `git status --short` 和 `git diff`，只提交这次任务的改动；`live/`、`runs/`、`data/`、`.env` 不进 git。
3. 在 Python 3.11 下运行：

   ```bash
   python -m ruff check src tests scripts .claude
   python -m pytest -q
   ```

   失败时只重跑失败的测试，修好后再跑一次完整的。
4. 改了因子库或注册表时，核对目录计数（命令和预期值在 `docs/factor-sets.md`「目录总览」），并同步改那张表。
5. 这次改动改变了 `docs/PROJECT_STATUS.md` 记的任何一项（PR 状态、回测结论、实盘、默认设置）时，在同一个 PR 里更新它和「最后更新」日期。
6. 回报实际运行的命令和通过数量；没跑的真实数据构建、回测要写「未验证」。
