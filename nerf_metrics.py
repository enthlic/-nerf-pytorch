"""计算 lego 测试集渲染结果的 PSNR / SSIM / LPIPS。

脚本假设当前目录是 nerf-pytorch 仓库根目录（run_nerf_all.sh 会切换好）。
用法：
    python nerf_metrics.py                          # 自动找 logs/blender_paper_lego 下最新 testset 目录
    python nerf_metrics.py --exp lego_full
    python nerf_metrics.py --renders logs/xxx/testset_200000 --gt data/nerf_synthetic/lego/test
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

TESTSKIP = 8  # 与数据集加载器一致：每 8 张取 1 张作测试


def latest_render_dir(exp: str) -> str:
    cands = glob.glob(os.path.join("logs", exp, "*testset*"))
    cands = [d for d in cands if os.path.isdir(d)]
    if not cands:
        raise SystemExit(f"在 logs/{exp}/ 下没找到 testset 目录，先运行渲染步骤")
    return max(cands, key=os.path.getmtime)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="blender_paper_lego")
    ap.add_argument("--renders", default=None)
    ap.add_argument("--gt", default="data/nerf_synthetic/lego/test")
    ap.add_argument("--skip", type=int, default=TESTSKIP)
    ap.add_argument("--no-lpips", action="store_true")
    a = ap.parse_args()

    rdir = a.renders or latest_render_dir(a.exp)
    renders = sorted(glob.glob(os.path.join(rdir, "*.png")))
    gts = sorted(glob.glob(os.path.join(a.gt, "r_*.png")))[:: a.skip]
    print(f"渲染目录: {rdir}  ({len(renders)} 张)")
    print(f"真值目录: {a.gt}  ({len(gts)} 张, 每 {a.skip} 张取 1)")
    n = min(len(renders), len(gts))
    if n == 0:
        raise SystemExit("没有可配对的图像")

    ps, ss = [], []
    for r, g in zip(renders[:n], gts[:n]):
        x = np.asarray(Image.open(r).convert("RGB"), dtype=np.float64) / 255.0
        y = np.asarray(Image.open(g).convert("RGB"), dtype=np.float64) / 255.0
        if x.shape != y.shape:
            x = np.asarray(
                Image.fromarray((x * 255).astype(np.uint8)).resize((y.shape[1], y.shape[0])),
                dtype=np.float64,
            ) / 255.0
        ps.append(psnr(y, x, data_range=1.0))
        ss.append(ssim(y, x, channel_axis=-1, data_range=1.0))

    print(f"PSNR  {np.mean(ps):.2f} dB   (论文 lego 32.54，全分辨率 800x800)")
    print(f"SSIM  {np.mean(ss):.3f}")
    print(f"配对数 {n}")

    if not a.no_lpips:
        try:
            import torch
            import lpips

            loss_fn = lpips.LPIPS(net="alex")
            vals = []
            for r, g in zip(renders[:n], gts[:n]):
                x = Image.open(r).convert("RGB").resize((256, 256))
                y = Image.open(g).convert("RGB").resize((256, 256))
                tx = torch.tensor(np.asarray(x), dtype=torch.float32).permute(2, 0, 1)[None] / 127.5 - 1
                ty = torch.tensor(np.asarray(y), dtype=torch.float32).permute(2, 0, 1)[None] / 127.5 - 1
                with torch.no_grad():
                    vals.append(loss_fn(tx, ty).item())
            print(f"LPIPS {np.mean(vals):.3f}")
        except Exception as exc:  # noqa: BLE001
            print("LPIPS 跳过:", exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
