function nerf_toy_demo()
% NERF_TOY_DEMO  NeRF 原理最小复现（纯 MATLAB + CPU，不依赖任何工具箱）
%
% 对应论文：Mildenhall et al., "NeRF: Representing Scenes as Neural Radiance
% Fields for View Synthesis", ECCV 2020。
%
% 流程（与论文第 3、4 节一一对应）：
%   1) 合成数据：解析渲染一个带条纹和镜面高光的球，得到多视角图像与射线
%   2) 场景表示：小 MLP，gamma(x) -> sigma（只依赖位置）；
%                [h, gamma(d)] -> RGB（颜色可依赖视角）
%   3) 体渲染：每条射线分层抖动采样 S 个点，离散化体渲染积分得到像素颜色
%   4) 损失与优化：渲染颜色与真值颜色的 MSE，手写反向传播 + Adam
%   5) 新视角合成：训练后渲染没见过的视角，输出 PSNR 与对比图
%
% 为了在 CPU 上几分钟内跑完，分辨率、网络宽度、采样数、迭代数都远小于论文；
% 省略了论文里的分层采样（粗/细双网络）、NDC 坐标、训练步数 20 万等工程细节。
%
% 运行：MATLAB 里直接运行 nerf_toy_demo，或命令行：
%   matlab -batch "nerf_toy_demo"
% 输出：脚本同目录下的 nerf_toy_result.png（GT / 渲染 / 深度）与 nerf_toy_loss.png
% 可选环境变量（调参/快速验证用）：NERF_ITERS, NERF_BATCH, NERF_SAMPLES,
%   NERF_RES, NERF_VIEWS, NERF_GRADCHECK=1

% ---------------------------------------------------------------- 0. 配置
cfg = default_config();
cfg.iters   = env_int('NERF_ITERS',   cfg.iters);
cfg.B       = env_int('NERF_BATCH',   cfg.B);
cfg.S       = env_int('NERF_SAMPLES', cfg.S);
cfg.res     = env_int('NERF_RES',     cfg.res);
cfg.n_train = env_int('NERF_VIEWS',   cfg.n_train);
cfg.W = cfg.res; cfg.H = cfg.res;
cfg.gradcheck = strcmp(getenv('NERF_GRADCHECK'), '1');

outdir = fileparts(mfilename('fullpath'));
if isempty(outdir), outdir = pwd; end

rng(cfg.seed, 'twister');
fprintf('NeRF toy: %dx%d, %d 训练视角, S=%d 采样, B=%d 射线/步, %d 步, 隐层 %d\n', ...
        cfg.W, cfg.H, cfg.n_train, cfg.S, cfg.B, cfg.iters, cfg.hidden);

% ---------------------------------------------------------------- 1. 合成数据
[eyesTrain, eyesTest] = make_cameras(cfg);
[train_org, train_dir, train_rgb, train_imgs] = build_rays(eyesTrain, cfg);
[test_org,  test_dir,  test_rgb,  test_imgs]  = build_rays(eyesTest,  cfg);
nRays = size(train_org, 1);
fprintf('训练射线 %d 条（%d 视角 x %dx%d）\n', nRays, cfg.n_train, cfg.W, cfg.H);

net = init_net(cfg);

if cfg.gradcheck
    fprintf('--- 梯度数值检查（解析梯度 vs 中心差分）---\n');
    grad_check(net, cfg);
    return;
end

% ---------------------------------------------------------------- 2. 训练
paramNames = {'W1','b1','W2','b2','W3','b3','Ws','bs','Wc1','bc1','Wc2','bc2'};
nP = numel(paramNames);
m = cell(1, nP); v = cell(1, nP);
for i = 1:nP
    m{i} = zeros(size(net.(paramNames{i})));
    v{i} = zeros(size(net.(paramNames{i})));
end
beta1 = 0.9; beta2 = 0.999; epsADAM = 1e-8;

histLoss = zeros(cfg.iters, 1);
t0 = tic;
for it = 1:cfg.iters
    idx = randi(nRays, cfg.B, 1);
    batch.org = train_org(idx, :);
    batch.dir = train_dir(idx, :);
    batch.gt  = train_rgb(idx, :);
    % 分层抖动采样：把 [near, far] 均分成 S 段，每段随机取一点
    u = rand(cfg.B, cfg.S);
    batch.t = cfg.near + (cfg.far - cfg.near) * ((0:cfg.S-1) + u) / cfg.S;

    [loss, grads] = loss_and_grads(net, batch, cfg);
    histLoss(it) = loss;

    % 指数衰减学习率
    lr = cfg.lr0 * (cfg.lr1 / cfg.lr0) ^ ((it - 1) / max(1, cfg.iters - 1));
    for j = 1:nP
        g = grads.(paramNames{j});
        m{j} = beta1 * m{j} + (1 - beta1) * g;
        v{j} = beta2 * v{j} + (1 - beta2) * (g .^ 2);
        mhat = m{j} / (1 - beta1 ^ it);
        vhat = v{j} / (1 - beta2 ^ it);
        net.(paramNames{j}) = net.(paramNames{j}) - lr * mhat ./ (sqrt(vhat) + epsADAM);
    end

    if it == 1 || mod(it, cfg.print_every) == 0 || it == cfg.iters
        fprintf('iter %5d/%d  loss %.6f  lr %.2e  elapsed %.1fs\n', ...
                it, cfg.iters, loss, lr, toc(t0));
    end
end
fprintf('训练结束，用时 %.1f s\n', toc(t0));

% ---------------------------------------------------------------- 3. 测试：新视角渲染
fprintf('渲染 %d 个新视角...\n', cfg.n_test);
psnrs = zeros(cfg.n_test, 1);
for k = 1:cfg.n_test
    eye = eyesTest(k, :);
    [img, depth] = render_view(net, eye, cfg);
    gt = test_imgs{k};
    psnrs(k) = 10 * log10(1 / max(1e-12, mean((img(:) - gt(:)).^2)));
    if k == 1, firstImg = img; firstDepth = depth; firstGT = gt; end
end
fprintf('新视角 PSNR: %s dB（平均 %.2f dB）\n', mat2str(psnrs.', 4), mean(psnrs));

% ---------------------------------------------------------------- 4. 可视化
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 960 340]);
subplot(1, 3, 1); imshow(firstGT); title('Ground truth (analytic)');
subplot(1, 3, 2); imshow(max(0, min(1, firstImg)));
title(sprintf('NeRF render  PSNR %.2f dB', psnrs(1)));
subplot(1, 3, 3); imagesc(firstDepth); axis image off;
colormap(gca, gray); caxis([cfg.near cfg.far]);
title('Predicted depth (expected t)');
print(fig, fullfile(outdir, 'nerf_toy_result.png'), '-dpng', '-r120');
close(fig);

fig2 = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 560 360]);
plot(histLoss); xlabel('iteration'); ylabel('MSE (RGB)');
title('Training loss'); grid on;
print(fig2, fullfile(outdir, 'nerf_toy_loss.png'), '-dpng', '-r120');
close(fig2);

fprintf('已保存：\n  %s\n  %s\n', ...
        fullfile(outdir, 'nerf_toy_result.png'), fullfile(outdir, 'nerf_toy_loss.png'));
end

% ======================================================================== 配置
function cfg = default_config()
cfg.seed = 7;
cfg.res = 48;            % 图像边长（48x48）
cfg.n_train = 16;        % 训练视角数（绕球一圈）
cfg.n_test = 3;          % 测试新视角数
cfg.fov = 40;            % 相机视场角（度）
cfg.camR = 3.1;          % 相机到原点距离
cfg.elev = 18;           % 相机仰角（度）
cfg.near = 2.0;          % 射线采样近端（世界单位）
cfg.far = 4.2;           % 射线采样远端
% 网络
cfg.Lpos = 4;            % 位置编码频率数（论文 10，这里 4）
cfg.Ldir = 2;            % 方向编码频率数（论文 4，这里 2）
cfg.hidden = 64;         % MLP 宽度（论文 256）
% 训练
cfg.S = 28;              % 每条射线采样点数（论文 64 粗 + 128 细）
cfg.B = 512;             % 每步射线数（论文 4096）
cfg.iters = 3000;        % 迭代步数（论文 10 万-30 万）
cfg.lr0 = 5e-3;
cfg.lr1 = 5e-4;
cfg.print_every = 100;
end

function val = env_int(name, default)
s = getenv(name);
if isempty(s), val = default; else, val = str2double(s); end
end

% ======================================================================== 相机与场景
function [eyesTrain, eyesTest] = make_cameras(cfg)
dAz = 2 * pi / cfg.n_train;
azTr = (0:cfg.n_train-1) * dAz;
azTe = (0.5 + (0:cfg.n_test-1)) * dAz;      % 落在训练视角之间，属于新视角
el = cfg.elev * pi / 180;
eyesTrain = cfg.camR * [cos(el)*cos(azTr(:)), cos(el)*sin(azTr(:)), sin(el)*ones(numel(azTr),1)];
eyesTest  = cfg.camR * [cos(el)*cos(azTe(:)), cos(el)*sin(azTe(:)), sin(el)*ones(numel(azTe),1)];
end

function dirs = camera_dirs(eye, W, H, fovDeg)
target = [0 0 0]; up = [0 0 1];
fwd = target - eye; fwd = fwd / norm(fwd);
right = cross(fwd, up); right = right / norm(right);
up2 = cross(right, fwd);
f = (W / 2) / tand(fovDeg / 2);
[X, Y] = meshgrid((0:W-1) + 0.5, (0:H-1) + 0.5);
px = (X(:) - W / 2) / f;
py = -(Y(:) - H / 2) / f;
dirs = fwd + px * right + py * up2;
dirs = dirs ./ sqrt(sum(dirs.^2, 2));
end

function [orgs, dirs, rgbs, imgs] = build_rays(eyes, cfg)
nPix = cfg.W * cfg.H;
nV = size(eyes, 1);
orgs = zeros(nV * nPix, 3);
dirs = zeros(nV * nPix, 3);
rgbs = zeros(nV * nPix, 3);
imgs = cell(nV, 1);
for v = 1:nV
    eye = eyes(v, :);
    d = camera_dirs(eye, cfg.W, cfg.H, cfg.fov);
    rgb = shade_scene(eye, d, cfg);
    idx = (v-1)*nPix + (1:nPix);
    orgs(idx, :) = repmat(eye, nPix, 1);
    dirs(idx, :) = d;
    rgbs(idx, :) = rgb;
    imgs{v} = reshape(rgb, cfg.H, cfg.W, 3);
end
end

function rgb = shade_scene(org, dirs, ~)
% 解析场景：一个半径 0.55 的球，颜色随法线的经纬条纹变化，并带视角相关的镜面高光。
% 背景为黑色（对应体渲染里背景项为 0）。
N = size(dirs, 1);
o = repmat(org, N, 1);
c = [0 0 0]; R = 0.55;
oc = o - c;
b = sum(oc .* dirs, 2);
ct = sum(oc .^ 2, 2) - R^2;
disc = b .^ 2 - ct;
hit = disc > 0;
t = -b - sqrt(max(disc, 0));
hit = hit & (t > 0);

rgb = zeros(N, 3);
if any(hit)
    p = o(hit, :) + t(hit) .* dirs(hit, :);
    n = p / R;
    lon = atan2(n(:,2), n(:,1));
    lat = asin(max(-1, min(1, n(:,3))));
    base = [0.55 + 0.45*cos(4*lon), ...
            0.55 + 0.45*cos(5*lat + 0.7), ...
            0.55 + 0.45*cos(3*lon + 2*lat)];
    L = [1 1 1.2]; L = L / norm(L);
    ndl = max(0, n * L.');
    vdir = -dirs(hit, :);
    hv = L + vdir;
    hv = hv ./ sqrt(sum(hv.^2, 2));
    spec = max(0, sum(n .* hv, 2)) .^ 25;
    rgb(hit, :) = min(1, base .* (0.25 + 0.75 * ndl) + 0.35 * spec);
end
end

% ======================================================================== 网络
function g = posenc(x, L)
% gamma(x) = [sin(2^0 pi x), cos(2^0 pi x), ..., sin(2^(L-1) pi x), cos(...)]
g = zeros(size(x, 1), size(x, 2) * 2 * L);
col = 0;
for l = 0:L-1
    w = (2 ^ l) * pi;
    g(:, col + (1:size(x,2))) = sin(w * x);
    col = col + size(x, 2);
    g(:, col + (1:size(x,2))) = cos(w * x);
    col = col + size(x, 2);
end
end

function net = init_net(cfg)
Dx = 3 * 2 * cfg.Lpos; Dd = 3 * 2 * cfg.Ldir; H = cfg.hidden;
net.W1 = randn(Dx, H) * sqrt(2 / Dx);   net.b1 = zeros(1, H);
net.W2 = randn(H, H)  * sqrt(2 / H);    net.b2 = zeros(1, H);
net.W3 = randn(H, H)  * sqrt(2 / H);    net.b3 = zeros(1, H);
net.Ws = randn(H, 1)  * sqrt(2 / H);    net.bs = -1.0;   % softplus(-1)≈0.31
net.Wc1 = randn(H + Dd, H) * sqrt(2 / (H + Dd)); net.bc1 = zeros(1, H);
net.Wc2 = randn(H, 3) * 0.1;            net.bc2 = zeros(1, 3);
end

function y = softplus(a)
y = max(a, 0) + log1p(exp(-abs(a)));
end

function [out, cache] = net_forward(net, x, d, cfg)
gx = posenc(x, cfg.Lpos);
gd = posenc(d, cfg.Ldir);
z1 = gx * net.W1 + net.b1;  h1 = max(z1, 0);
z2 = h1 * net.W2 + net.b2;  h2 = max(z2, 0);
z3 = h2 * net.W3 + net.b3;  h3 = max(z3, 0);
a  = h3 * net.Ws + net.bs;
sigma = softplus(a);
u  = [h3, gd];
zc = u * net.Wc1 + net.bc1; hc = max(zc, 0);
zrgb = hc * net.Wc2 + net.bc2;
rgb = 1 ./ (1 + exp(-zrgb));
out.sigma = sigma; out.rgb = rgb;
if nargout > 1
    cache = struct('gx', gx, 'z1', z1, 'h1', h1, 'z2', z2, 'h2', h2, ...
                   'z3', z3, 'h3', h3, 'a', a, 'u', u, 'zc', zc, 'hc', hc, 'rgb', rgb);
end
end

function g = net_backward(net, cache, drgb, dsigma)
c = cache;
gz = drgb .* c.rgb .* (1 - c.rgb);
g.Wc2 = c.hc' * gz;   g.bc2 = sum(gz, 1);
dhc = gz * net.Wc2';
gzc = dhc .* (c.zc > 0);
g.Wc1 = c.u' * gzc;   g.bc1 = sum(gzc, 1);
du = gzc * net.Wc1';
dh3 = du(:, 1:size(c.h3, 2));
da = dsigma .* (1 ./ (1 + exp(-c.a)));        % softplus'
g.Ws = c.h3' * da;    g.bs = sum(da);
dh3 = dh3 + da * net.Ws';
gz3 = dh3 .* (c.z3 > 0);
g.W3 = c.h2' * gz3;   g.b3 = sum(gz3, 1);
dh2 = gz3 * net.W3';
gz2 = dh2 .* (c.z2 > 0);
g.W2 = c.h1' * gz2;   g.b2 = sum(gz2, 1);
dh1 = gz2 * net.W2';
gz1 = dh1 .* (c.z1 > 0);
g.W1 = c.gx' * gz1;   g.b1 = sum(gz1, 1);
end

% ======================================================================== 体渲染 + 反向
function [loss, grads] = loss_and_grads(net, batch, cfg)
org = batch.org; dir = batch.dir; gt = batch.gt; t = batch.t;
B = size(org, 1); S = size(t, 2);

% 每条射线的 S 个三维采样点
P = zeros(B, S, 3);
for k = 1:3
    P(:, :, k) = org(:, k) + dir(:, k) .* t;      % 隐式扩展：B×S
end
X = reshape(P, [], 3);                            % (B*S)×3，b 变化最快
D = repmat(dir, S, 1);                            % 同顺序 (b + (s-1)B)

[fwd, cache] = net_forward(net, X, D, cfg);
sig = reshape(fwd.sigma, B, S);                   % 对应 (b, s)
col = reshape(fwd.rgb, B, S, 3);

dt = [diff(t, 1, 2), cfg.far - t(:, end)];        % B×S
alpha = 1 - exp(-max(sig, 0) .* dt);
T = cumprod([ones(B, 1), 1 - alpha(:, 1:S-1)], 2); % 透射率 T_i = prod_{j<i}(1-a_j)
w = T .* alpha;

C = zeros(B, 3);
for k = 1:3
    C(:, k) = sum(w .* col(:, :, k), 2);
end
loss = mean((C - gt) .^ 2, 'all');

if nargout < 2
    grads = [];
    return;
end

% ---- 体渲染反向：dL/dtau_s = sum_k dC_k (T_{s+1} c_{s,k} - sum_{i>s} w_i c_{i,k})
dC = 2 * (C - gt) / (B * 3);                      % B×3
Tnext = T .* (1 - alpha);
dtau = zeros(B, S);
drgbMat = zeros(B, S, 3);
for k = 1:3
    wc = w .* col(:, :, k);
    Safter = cumsum(wc, 2, 'reverse') - wc;       % sum_{i>s}
    dtau = dtau + dC(:, k) .* (Tnext .* col(:, :, k) - Safter);
    drgbMat(:, :, k) = w .* dC(:, k);             % dL/dc_{s,k} = w_s * dC_k
end
dsig = dtau .* dt;                                % tau = sigma * delta
drgb = reshape(drgbMat, [], 3);
dsig = reshape(dsig, [], 1);

grads = net_backward(net, cache, drgb, dsig);
end

% ======================================================================== 渲染新视角
function [img, depth] = render_view(net, eye, cfg)
dirs = camera_dirs(eye, cfg.W, cfg.H, cfg.fov);
N = size(dirs, 1);
org = repmat(eye, N, 1);
S = cfg.S;
step = (cfg.far - cfg.near) / S;
t = cfg.near + ((1:S) - 0.5) * step;              % 均匀中点采样（推理时不用抖动）
t = repmat(t, N, 1);

C = zeros(N, 3);
Dexp = zeros(N, 1);
Wtot = zeros(N, 1);
chunk = 1024;
for s0 = 1:chunk:N
    idx = s0:min(N, s0 + chunk - 1);
    B = numel(idx);
    tt = t(idx, :);
    P = zeros(B, S, 3);
    for k = 1:3
        P(:, :, k) = org(idx, k) + dirs(idx, k) .* tt;
    end
    X = reshape(P, [], 3);
    D = repmat(dirs(idx, :), S, 1);
    fwd = net_forward(net, X, D, cfg);
    sig = reshape(fwd.sigma, B, S);
    col = reshape(fwd.rgb, B, S, 3);
    dt = repmat(step, B, S);
    alpha = 1 - exp(-max(sig, 0) .* dt);
    T = cumprod([ones(B, 1), 1 - alpha(:, 1:S-1)], 2);
    w = T .* alpha;
    for k = 1:3
        C(idx, k) = sum(w .* col(:, :, k), 2);
    end
    Wtot(idx) = sum(w, 2);
    Dexp(idx) = sum(w .* tt, 2) ./ max(Wtot(idx), 1e-8);
end
img = reshape(min(1, max(0, C)), cfg.H, cfg.W, 3);
depth = reshape(Dexp, cfg.H, cfg.W);
depth(reshape(Wtot, cfg.H, cfg.W) < 0.05) = cfg.far;
end

% ======================================================================== 梯度检查
function grad_check(net, cfg)
rng(123, 'twister');
B = 2; S = 4;
org = rand(B, 3) + [0.5 0.5 0.5];
dir = randn(B, 3); dir = dir ./ sqrt(sum(dir.^2, 2));
gt = rand(B, 3);
t = sort(rand(B, S) * (cfg.far - cfg.near) + cfg.near, 2);
batch = struct('org', org, 'dir', dir, 'gt', gt, 't', t);
[~, g] = loss_and_grads(net, batch, cfg);
names = fieldnames(net);
h = 1e-6;
worst = 0;
for i = 1:numel(names)
    f = names{i}; W = net.(f);
    reps = min(3, numel(W));
    for r = 1:reps
        k = randi(numel(W));
        np = net; np.(f)(k) = np.(f)(k) + h;
        nm = net; nm.(f)(k) = nm.(f)(k) - h;
        lp = loss_and_grads(np, batch, cfg);
        lm = loss_and_grads(nm, batch, cfg);
        num = (lp - lm) / (2 * h);
        ana = g.(f)(k);
        rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana));
        worst = max(worst, rel);
        fprintf('  %-4s[%4d]  ana=% .5e  num=% .5e  rel=%.2e\n', f, k, ana, num, rel);
    end
end
fprintf('最差相对误差：%.2e\n', worst);
end
