# NeRF 原理最小复现（MATLAB，纯 CPU）

一个文件 `nerf_toy_demo.m` 展示 NeRF 的全部核心机制，**不依赖任何工具箱**（不需要 Deep Learning Toolbox，反向传播是手写的）。

流程：解析渲染一个彩色球场景得到多视角图像与射线 → 小 MLP 学"位置+方向 → 密度/颜色" → 体渲染积分 → 与真值像素算 MSE → 手写反传 + Adam → 渲染没见过的视角。

## 运行

在 MATLAB 里 `cd` 到本目录，直接运行：

```matlab
nerf_toy_demo
```

或命令行：

```bash
matlab -batch "nerf_toy_demo"
```

- 环境：R2018b 及以上（用到了隐式扩展、`mean(...,'all')`、`cumsum(...,'reverse')`），本机 **R2025b 实测通过**。
- 耗时：默认配置训练 3000 步，本机 CPU 用时约 **352 秒**（不含 MATLAB 启动）；官方推荐先完整跑一遍再改参数。
- 输出（保存在本目录）：
  - `nerf_toy_result.png`：真值 ｜ NeRF 新视角渲染 ｜ 预测深度（按射线累积权重加权的期望深度）
  - `nerf_toy_loss.png`：训练损失曲线

本机实测（默认配置）：3 个新视角 PSNR = 34.81 / 27.63 / 26.56 dB，平均 **29.67 dB**。注意 PSNR 按 48×48 整幅图算、黑背景占一半以上且分辨率极低，**只能说明原理跑通，不能与论文 32.54 直接比较**。

## 和论文的对应关系

| 论文组件 | 本 demo 的做法 | 论文设置 |
|---|---|---|
| 场景表示 MLP | 3 层 64 宽的 ReLU 主干；密度只取位置，颜色拼接方向 | 8 层 256 宽（粗）+ 细网络 |
| 位置编码 γ(x)、γ(d) | 频率数 L=4 / 2（共 24 / 12 维） | L=10 / 4 |
| 射线生成 | 理想针孔，FOV 40°，16 个环绕视角、48×48 | 真实相机 / Blender 200 张 |
| 体积渲染 | 每条射线 28 个分层抖动采样点，`alpha = 1-exp(-sigma*dt)`，黑背景 | 64 粗 + 128 细，白背景 / NDC |
| 损失 | 渲染 RGB 与真值 RGB 的 MSE | 同 |
| 优化 | 手写反向传播 + Adam，lr 5e-3 指数降到 5e-4，3000 步 | Adam 5e-4→5e-5，10 万–30 万步 |
| 测试 | 3 个落在训练视角之间的新视角，PSNR + 深度图 | 200 张测试图，PSNR/SSIM/LPIPS |

场景是解析定义的（半径 0.55 的球：经纬条纹漫反射 + 与视角相关的镜面高光 + 黑色背景），因此真值图像和射线的对应关系是精确的，方便检查体渲染和反传是否写对。

## 刻意省略的部分（为了能在 CPU 上快速跑通）

- 分层采样（粗网络 + 细网络）；
- 真实前向场景用的 NDC 坐标；
- 论文的 800×800、4096 射线/批、20 万步；
- 白背景、SSIM / LPIPS 指标。

## 代码结构（都在 `nerf_toy_demo.m` 里）

| 函数 | 作用 |
|---|---|
| `default_config` | 所有超参数集中在这里 |
| `make_cameras` / `camera_dirs` / `build_rays` | 相机位置、像素到射线、数据组装 |
| `shade_scene` | 解析真值：球面求交 + 条纹颜色 + Phong 式高光 |
| `posenc` | 位置编码（sin/cos 多频） |
| `init_net` / `net_forward` / `net_backward` | MLP 前向与手写反向 |
| `loss_and_grads` | 体渲染积分 + 损失 + 体渲染反向，返回全部参数梯度 |
| `render_view` | 新视角渲染（均匀中点采样，输出 RGB 和期望深度） |
| `grad_check` | 解析梯度 vs 中心差分数值梯度 |

## 验证与调参

- **梯度检查**（实测最差相对误差 4.87e-08）：

  ```bash
  NERF_GRADCHECK=1 matlab -batch "nerf_toy_demo"
  ```

- 环境变量可改配置，例如快速试跑：

  ```bash
  NERF_ITERS=500 NERF_RES=32 NERF_VIEWS=8 matlab -batch "nerf_toy_demo"
  ```

  可用的有：`NERF_ITERS`、`NERF_BATCH`（每步射线数）、`NERF_SAMPLES`（每条射线采样点数）、`NERF_RES`（边长）、`NERF_VIEWS`（训练视角数）、`NERF_GRADCHECK`。

- 想更接近论文：把 `default_config` 里的 `Lpos` 调到 8–10、`hidden` 调到 128、`iters` 调到 10000+，并在 `shade_scene` 里换成更复杂的场景。CPU 上会更慢，属于预期。
