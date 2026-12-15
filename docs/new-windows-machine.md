# 迁移到新的 Windows 计算机

盘点时间：2026-12-08（美西时间），旧机器是 ROG Zephyrus G16（16 GB 内存）。
新机器上项目放在 **`F:\项目\RQuant2.0`**（新机的 D 盘是 U 盘）。`config/default.yaml` 的数据和结果路径是相对项目目录的，
换路径不影响运行；文档里写的 `D:\自己瞎搞\RQuant2.0` 在新机上都换成 `F:\项目\RQuant2.0`。
Claude 的项目记忆目录名由项目路径生成（每个非字母数字字符换成 `-`），新机上是
`C:\Users\<用户>\.claude\projects\F-----RQuant2-0\memory`（旧机是 `D-------RQuant2-0`）。

## 1. 离开旧机器之前

1. 代码：2026-12-08 已确认所有要保留的代码都在 GitHub 上；只在本地的旧分支、WIP 提交和 stash 按用户要求删掉了。
2. **不要拷 `.git`**：新机器直接 `git clone`。旧机器 `.git` 里 2026-11-05 留下的 71 GB 无引用对象已在 2026-12-08 用 `git gc` 清掉。
3. 不要从 WSL 里对 Windows 仓库跑 git（路径不同，会把所有 worktree 当成失效的清掉）；删 worktree 只用 Windows 的 git。

## 2. 要拷到新机器的东西

用移动硬盘或局域网共享，`robocopy` 拷贝（`/MT:16` 多线程，`/R:1 /W:1` 遇到占用文件不久等）：

```powershell
robocopy D:\自己瞎搞\RQuant2.0\data   <目标>\RQuant2.0\data   /E /MT:16 /R:1 /W:1 /XD qlib.previous.*
robocopy D:\自己瞎搞\RQuant2.0\runs   <目标>\RQuant2.0\runs   /E /MT:16 /R:1 /W:1
robocopy D:\自己瞎搞\RQuant2.0\reports <目标>\RQuant2.0\reports /E /MT:16 /R:1 /W:1
```

| 内容 | 大小 | 说明 |
| --- | --- | --- |
| `data/raw`、`data/canonical`、`data/minutes` | 7.5 + 2.5 + 3.8 GB | Tushare 原始和标准化数据。能重下，但要按积分限速跑很多小时，**拷贝** |
| `data/qlib` | 0.65 GB | 可由 `rquant data build-qlib` 重建，体积小，直接拷 |
| `data/factors-main/*`（11 个因子集） | 77 GB | 沪深主板因子库，可重建（每个几十分钟到几小时），有硬盘空间就拷 |
| `data/factors-sh_main/jq240` | 5.5 GB | 实盘用的因子库，**拷贝** |
| `data/rdagent`、`data/cache` | 0.2 GB | 拷贝 |
| `runs/walk-forward` | 32 GB | 回测结果，`PROJECT_STATUS.md` 引用的 run id 都在这里，**拷贝** |
| `runs/` 其他、`reports/` | < 1 GB | 拷贝 |
| 主 checkout 根目录的 `ptrade_*.py`、`qmt_*.py`、`qmt_model_2026.json` | < 5 MB | 交给用户的实盘文件和对账脚本，没有进仓库，**拷贝**（可以先只拷不带 `.before-*`、`.dryrun` 后缀的） |
| `C:\Users\<用户>\.claude\projects\D-------RQuant2-0\memory` | < 1 MB | Claude 的项目记忆，**拷贝**到新机的 `...\projects\F-----RQuant2-0\memory` |

不用拷：`data/qlib.previous.*`（旧的 qlib provider 备份，1.3 GB）、`.pytest_cache`、`.ruff_cache`、`mlruns`（几乎为空）、
`.claude/worktrees/*`（都是干净的、已推送的 worktree）、conda 环境（新机重建）。

## 3. 新机器搭建

1. 系统和工具
   - Git for Windows；GitHub 登录（浏览器或 Git Credential Manager）。
   - Visual Studio 2022 生成工具，勾选「使用 C++ 的桌面开发」（KunQuant 需要 `cl.exe`）。
   - Miniconda（装在用户目录即可）。conda 路径里有中文时，先设 `PYTHONUTF8=1`：
     ```powershell
     [Environment]::SetEnvironmentVariable('PYTHONUTF8','1','User')
     ```
   - NVIDIA 驱动（新机有显卡时；只有 GRU/ALSTM 等神经网络模型用得上）。
2. 代码：2026-12-08 整个项目目录（含 `.git`）已用 U 盘拷到 `F:\项目\RQuant2.0`，只需更新：
   ```powershell
   cd F:\项目\RQuant2.0
   git worktree prune
   git config core.autocrlf false
   git pull
   ```
   新装的 Git for Windows 默认 `core.autocrlf true`，检出的文件会变成 CRLF，`tests/test_qmt_paper.py` 的实盘外壳检查会失败，
   生成的 PTrade 文件也会和旧机器的 LF 版本不同。仓库里关掉它后重新检出一次（工作区没有已跟踪的改动时）：
   `git rm -r --cached -q .` 然后 `git reset --hard`。
   新机 git 没有设 `user.name` / `user.email`，提交前要设（或提交时用 `git -c user.name=... -c user.email=...`）。
   `gh` 用 `winget install GitHub.cli` 安装后要 `gh auth login` 登录一次才能开 PR。
3. 环境（只用 conda-forge，旧机器没有接受 defaults 频道的条款）
   ```powershell
   cd F:\项目\RQuant2.0
   conda create -n rquant --override-channels -c conda-forge python=3.11 pip llvm-openmp
   conda activate rquant
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   pip install -e .[dev,nn]
   ```
   旧机器上的关键版本：Python 3.11.17、pyqlib 0.9.7、KunQuant 0.1.11、TA-Lib 0.8.2、tushare 1.4.29、lightgbm 4.7.0、
   numpy 1.26.4、pandas 2.3.3、pyarrow 21.0.0、torch 2.8.0+cu128。
   如果 `import rquant` 报编码错误或 `No module named 'rquant'`：把 `site-packages` 里可编辑安装的
   `_editable_impl_rquant.pth` 另存为 GBK（旧机器和新机器都遇到过，项目路径里的中文按 UTF-8 写进去后读不出来）。
   新机 2026-12-08 实装：Miniconda、VS 2022 生成工具和 GitHub CLI 都用 winget 装（`Anaconda.Miniconda3 --scope user`、
   `Microsoft.VisualStudio.2022.BuildTools` 加 `--override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"`、
   `GitHub.cli`）；torch 装到的是 2.11.0+cu128，能用 RTX 5070 Ti。其他关键版本和旧机器相同。
   conda 没有加到 PATH，用 `C:\Users\<用户>\miniconda3\Scripts\conda.exe` 或开始菜单的 Anaconda Prompt。
   拷过来的 `factors-main` 要放在 `data\factors-main`（不是项目根目录）。
4. Tushare token：在新机器上设用户环境变量 `TUSHARE_TOKEN`（值从旧机器的「环境变量」里抄，不要写进任何文件）。
5. 拷回第 2 节的数据，然后检查：
   ```powershell
   rquant doctor
   python -m ruff check src tests
   python -m pytest -q
   ```
6. 可选
   - RD-Agent：按 `docs/rdagent.md` 在新机重装 WSL2 Ubuntu-22.04（旧机器 RD-Agent 已暂停，不必迁移 WSL 磁盘）。
     新机内存大，`.wslconfig` 的内存上限可以调高。
   - 视频配音的 `cosyvoice` 环境（6 GB）和 `gemini` 环境、`gemini-api` CLI：用到时再装，API key 放系统钥匙串或环境变量。

## 4. 实盘

- PTrade 策略跑在券商服务器上，换电脑不影响每天下单。新电脑只用来重新生成实盘文件和对账。
- 搭好之后先做一次对账：用新机器重新生成 `trading/ptrade/generated/` 里的文件（PR #37 以前在 `ptrade/generated/`），和旧机器交出去的版本比较，确认没有差别再用新机器生成的文件。
  2026-12-08 已在新机对过：`python ptrade/build_main_blend.py`（分支 `claude/project-thread-406dhr`）生成的
  `main_blend_ptrade_live.py` 和交出去的 `ptrade_main_blend_live.py`、提交 `b84e276`（x70）生成的 `jq240_ptrade_live.py` 和
  `ptrade_jq240_live.py`，都只差 `LIVE_DRY_RUN`（交出去的是 `False`，生成的是 `True`）；406dhr 上其余生成文件和提交的版本逐行相同。
  这两个交出去的文件后来移到了 `live\archive\ptrade\`（见 `live\README.md`）。
- 2026-12-09 新机设好 `TUSHARE_TOKEN` 后 `rquant doctor` 状态 ok（Tushare 权限检查全部通过）。
- 任何 agent 都不能在没有用户确认时改 `LIVE_DRY_RUN` 或下真实订单（见 `PROJECT_STATUS.md`）。

## 5. 新机器的内存

旧机器 16 GB 是瓶颈（walk-forward、神经网络和 NN 的 pytest 都要至少 6 GB 空闲）。新机器是 64 GB 内存
（Ryzen 9 9950X3D，RTX 5070 Ti 16 GB），`PROJECT_STATUS.md` 第 1 节已在 2026-12-08 更新，不再要求每次运行前查空闲内存。
