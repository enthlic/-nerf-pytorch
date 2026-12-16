# NeRF 复现（路线 A：云 GPU）

**注意**：这台笔记本是给 Colab 写的（路径 `/content`、依赖 CUDA）。本机没有 NVIDIA 显卡，**不要在本机 VS Code 里直接跑**，训练跑不动。

## 从 GitHub 克隆（Colab）

仓库：<https://github.com/enthlic/-nerf-pytorch>

在 Colab 新建 notebook 后：

```python
%cd /content
!git clone https://github.com/enthlic/-nerf-pytorch.git nerf-repro
%cd /content/nerf-repro
```

- 仓库目前是私有的：直接 clone 会被要求登录，需改用 PAT，或先在 GitHub 仓库设置里改成 Public。
- 本仓库只含复现说明、notebook 与脚本；上游代码 yenchenlin/nerf-pytorch 和 lego 数据由 notebook 第 1、2 节自动克隆、下载。

- 浏览器路线：`NeRF_colab.ipynb` 上传 Colab / Kaggle，选 T4 GPU，从上到下执行。
- VS Code 路线：Remote-SSH 连一台带 NVIDIA 的 Linux 机器（AutoDL 等），上传本目录后 `bash run_nerf_all.sh`（全分辨率加 `FULL=1`）。脚本自行装依赖、下数据、训练、渲染、算指标。

- 代码：yenchenlin/nerf-pytorch（PyTorch 重实现，与官方 TF 版数值对齐）。
- 场景：lego（NeRF Synthetic）。论文基准：单场景 PSNR 32.54（800×800，100 视图），八场景平均 31.01。
- 流程：检查 GPU → 装依赖（不照装 requirements 里的 torch 1.11）→ `download_example_data.sh` 下数据 → 训练（自动续训）→ `--render_only --render_test` 渲染 → PSNR/SSIM/LPIPS。

关键点：
1. `configs/lego.txt` 是半分辨率 400×400、1024 射线/批；论文是 800×800、4096 射线/批。要对齐数字需 `sed` 出全分辨率配置并加 `--N_rand 4096`。
2. torch 2.6+ 的 `torch.load` 默认 `weights_only=True`，会加载 ckpt 失败；笔记本里已用 `sed` 补上 `weights_only=False`。
3. 断线后重跑训练格即可，脚本自动读取 `logs/blender_paper_lego/` 下最新的 `*.tar` 继续。
