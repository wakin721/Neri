# Neri Release Bot

机器人从 `main` 读取发布逻辑。它只处理 `wakin721/Neri` 的 `nightly` 分支最新提交，不签出或执行该提交中的脚本。两个工作流都必须来自同一提交的 push，并且要求的测试、打包和验收步骤必须成功。

## 发布预览版

1. 在 `nightly` 同步 `system/version.py` 和 `frontend/pubspec.yaml` 的版本号，例如 `3.1.3-alpha1`。支持 alpha、beta、rc 加正整数。更新版本时提交 pubspec 可以触发性能检查。
2. 在 `res/demo/README_Update.md` 最前面按原格式新增该版本的更新日志。
3. 推送后查看 [自动发布](https://github.com/wakin721/Neri/actions/workflows/neri-release.yml)。Windows 构建和性能验证中较早结束的工作流会先检查另一项状态。较晚结束的工作流会再次检查，当两者都成功时才发布。

版本以主版本、次版本、修订号及预览阶段和编号比较。提交短码用于追溯，同版本不同提交不会重复发布。机器人直接使用已验收的 Windows ZIP，核对目录、版本、构建号、提交短码、更新日志、CRC 和 SHA-256，在草稿中上传 ZIP 和校验文件并复核 GitHub 记录的摘要。预览版不更改最新正式版。

## 复核、重试和正式版

在 Actions 打开 **Neri Release Bot → Run workflow**，选择 `main`。填写 Windows 成功运行页面 URL 中 `/runs/` 后的数字，不填运行序号或单个 job 的编号。默认勾选 `dry_run`，只读检查通过后可取消勾选重新运行。只能复用未过期、对应当前 nightly 的成功构建。原构建产物保留 14 天。

正式版使用 `X.Y.Z` 或 `X.Y.Z-release`，必须手动填写完全一致的 `stable_version` 并通过 `neri-stable` 环境审批。若上传中断，可重跑同一构建，机器人会核对草稿和已有附件，避免覆盖冲突内容。

两个环境 `neri-preview` 和 `neri-stable` 均只允许 `main` 部署。环境变量 `NERI_APP_CLIENT_ID` 和环境机密 `NERI_APP_PRIVATE_KEY` 对应仅安装在此仓库的私有 GitHub App。构建任务不持有发布密钥。自动发布只更新 GitHub，国内下载源需要独立核对同步状态。
