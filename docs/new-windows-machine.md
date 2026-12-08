# 迁移到新的 Windows 计算机

盘点时间：2026-12-08（美西时间），旧机器是 ROG Zephyrus G16（16 GB 内存）。
新机器上**仍然把项目放在 `D:\自己瞎搞\RQuant2.0`**：实盘说明、`docs/rdagent.md`、`docs/adding-factor-sets.md` 和
Claude 的项目记忆（`C:\Users\<用户>\.claude\projects\D-------RQuant2-0\memory`，目录名由项目路径生成）都按这个路径写。
如果新机没有 D 盘，可以用 `subst D: <某个目录>` 或者分区时留一个 D 盘。

## 1. 离开旧机器之前

1. 代码：所有分支都已在 GitHub 上，除了下面三处（等用户确认后推到一个备份分支）：
   - `local/jkp153`（2026-10-24，5 个提交，内容已经以别的形式合并进 main）；
   - `codex/rquant-subagent-rules` 上的 WIP 提交 `f0891dd`（2026-11-08 从主 checkout 存下的未提交改动）；
   - `stash@{0}`（2026-10-28 Codex 合 PR 前的备份）和主 checkout 里未跟踪的 china_anomalies / jkp406 文件。
2. **不要拷 `.git`**：新机器直接 `git clone`。旧机器 `.git` 有约 71 GB 是 2026-11-05 留下的无引用对象（没有任何分支、
   reflog 指向它们），`git gc --prune=now` 可以清掉。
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
| `C:\Users\<用户>\.claude\projects\D-------RQuant2-0\memory` | < 1 MB | Claude 的项目记忆，**拷贝**到新机同一位置 |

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
2. 代码
   ```powershell
   New-Item -ItemType Directory -Force D:\自己瞎搞
   git clone https://github.com/RUIQI1811/RQuant2.0.git D:\自己瞎搞\RQuant2.0
   ```
3. 环境（只用 conda-forge，旧机器没有接受 defaults 频道的条款）
   ```powershell
   cd D:\自己瞎搞\RQuant2.0
   conda create -n rquant --override-channels -c conda-forge python=3.11 pip llvm-openmp
   conda activate rquant
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   pip install -e .[dev,nn]
   ```
   旧机器上的关键版本：Python 3.11.17、pyqlib 0.9.7、KunQuant 0.1.11、TA-Lib 0.8.2、tushare 1.4.29、lightgbm 4.7.0、
   numpy 1.26.4、pandas 2.3.3、pyarrow 21.0.0、torch 2.8.0+cu128。
   如果 `import rquant` 报编码错误：把 `site-packages` 里可编辑安装的 `.pth` 文件另存为 GBK（旧机器遇到过）。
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
- 搭好之后先做一次对账：用新机器重新生成 `ptrade/generated/` 里的文件，和旧机器交出去的版本比较，确认没有差别再用新机器生成的文件。
- 任何 agent 都不能在没有用户确认时改 `LIVE_DRY_RUN` 或下真实订单（见 `PROJECT_STATUS.md`）。

## 5. 新机器的内存

旧机器 16 GB 是瓶颈（walk-forward、神经网络和 NN 的 pytest 都要至少 6 GB 空闲）。新机器内存够了以后，
更新 `PROJECT_STATUS.md` 第 1 节的机器描述和内存限制。
