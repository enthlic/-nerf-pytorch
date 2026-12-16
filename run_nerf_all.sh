#!/usr/bin/env bash
# NeRF (lego) 一键复现脚本 —— 适用于任意带 NVIDIA 显卡的 Linux 机器
# 用法：bash run_nerf_all.sh            # 默认半分辨率 200k 迭代
#       FULL=1 bash run_nerf_all.sh     # 全分辨率 + 4096 射线/批（贴论文数字用，耗时长）
set -e

WORK="${WORK:-$HOME/nerf_repro}"
EXTRA="${EXTRA:-}"
mkdir -p "$WORK"
cd "$WORK"

# 1) 代码
if [ ! -d nerf-pytorch ]; then
  git clone -q https://github.com/yenchenlin/nerf-pytorch.git
fi
cd nerf-pytorch

# 2) 依赖（不要照装 requirements.txt，里面钉死了 torch==1.11.0）
if ! python -c "import torch" 2>/dev/null; then
  echo ">> 未检测到 torch，安装 PyTorch（CUDA 版请按显卡型号到官网选命令）"
  python -m pip install -q torch torchvision
fi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -m pip install -q imageio imageio-ffmpeg matplotlib configargparse tensorboard tqdm opencv-python scikit-image lpips

# 3) torch 2.6+ 的 torch.load 默认 weights_only=True，会导致加载 ckpt 失败
sed -i 's/torch.load(ckpt_path)/torch.load(ckpt_path, weights_only=False)/' run_nerf.py
grep -n "torch.load" run_nerf.py

# 4) 数据（lego + fern，约 1 GB）
if [ ! -d data/nerf_synthetic/lego ]; then
  bash download_example_data.sh
fi
echo "train: $(ls data/nerf_synthetic/lego/train | wc -l)  test: $(ls data/nerf_synthetic/lego/test | wc -l)"

# 5) 训练
if [ "${FULL:-0}" = "1" ]; then
  CONFIG=configs/lego_full.txt
  EXP=lego_full
  sed 's/half_res = True/half_res = False/' configs/lego.txt > "$CONFIG"
  echo ">> 全分辨率模式：800x800, N_rand=4096"
  python run_nerf.py --config "$CONFIG" --basedir ./logs --expname "$EXP" --N_rand 4096 $EXTRA
else
  CONFIG=configs/lego.txt
  EXP=blender_paper_lego
  echo ">> 默认模式：半分辨率 400x400, N_rand=1024（configs/lego.txt）"
  python run_nerf.py --config "$CONFIG" --basedir ./logs $EXTRA
fi

# 6) 渲染测试集
python run_nerf.py --config "$CONFIG" --basedir ./logs --expname "$EXP" --render_only --render_test $EXTRA

# 7) 指标
python "$(dirname "$0")/nerf_metrics.py" --exp "$EXP"
