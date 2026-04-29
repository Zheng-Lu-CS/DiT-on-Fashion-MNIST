# Fashion-MNIST Latent DiT

这是一个从零训练的 Fashion-MNIST latent diffusion transformer 项目。流程分两步：先训练卷积 VAE，把 `1x28x28` 图像压到 `4x7x7` latent；再训练 class-conditional DiT 在 latent 空间中预测扩散噪声，最后用 VAE decoder 还原图像。

## 环境安装

建议使用 Python 3.10-3.12。当前机器如果是 Python 3.13，PyTorch wheel 支持可能依赖最新版本，训练环境更推荐单独建一个 conda/venv：

```bash
pip install -r requirements.txt
```

H100/CUDA 环境请按 PyTorch 官方页面选择与你 CUDA 版本匹配的安装命令：
https://docs.pytorch.org/get-started/locally/

## 一键启动

高质量默认训练：

```bash
python scripts/run_all.py --config configs/full.yaml
```

断点续训：

```bash
python scripts/run_all.py --config configs/full.yaml --resume auto
```

快速跑通全流程：

```bash
python scripts/run_all.py --config configs/quick.yaml
```

单独执行：

```bash
python scripts/train_vae.py --config configs/full.yaml
python scripts/train_dit.py --config configs/full.yaml --resume auto
python scripts/visualize.py --config configs/full.yaml --checkpoint outputs/checkpoints/latest_dit.pt
```

## 模型细节

VAE 使用卷积 encoder/decoder 和残差块。encoder 两次 stride-2 下采样得到 `7x7` 特征图，并输出 `mu/logvar`；decoder 用转置卷积恢复到 `28x28`。训练损失为：

```text
loss = MSE(reconstruction, image) + beta_kl * KL(q(z|x) || N(0, I))
```

默认 `beta_kl=1e-4`，优先保证 latent 可重建性，同时保留可插值结构。

DiT 使用 `7x7=49` 个 latent token，每个 token 对应一个空间位置的 4 维 latent 向量。模型包含：

- sinusoidal timestep embedding
- Fashion-MNIST label embedding
- classifier-free guidance label dropout
- AdaLN-Zero Transformer blocks
- epsilon prediction diffusion objective
- EMA 权重用于验证和采样

扩散过程使用 cosine beta schedule。默认训练 1000 个 diffusion timesteps，采样使用 DDIM 100 步。

## 配置说明

主要配置在 `configs/full.yaml`：

- `data.batch_size`: 默认 512，适合单张 H100。
- `data.augment`: 训练集启用 random affine、horizontal flip、random erasing。
- `vae.epochs`: VAE 最大训练 epoch。
- `dit.epochs`: DiT 最大训练 epoch。
- `runtime.amp_dtype`: 默认 `bf16`，适合 H100。
- `diffusion.cfg_scale`: classifier-free guidance 强度。
- `visualization.num_samples`: 生成样本数量。

学习率策略为 linear warmup + cosine decay。VAE 和 DiT 都保存完整 checkpoint，包含模型、优化器、scheduler、AMP scaler、epoch、best metric、config；DiT 额外保存 EMA。

## 输出内容

默认输出目录为 `outputs/`：

- `outputs/checkpoints/best_vae.pt`
- `outputs/checkpoints/latest_vae.pt`
- `outputs/checkpoints/best_dit.pt`
- `outputs/checkpoints/latest_dit.pt`
- `outputs/samples/final_samples.png`
- `outputs/samples/denoise_grid.png`
- `outputs/analysis/attention_focus.png`
- `outputs/analysis/latent_heatmap.png`
- `outputs/analysis/latent_heatmap_class_norms.png`
- `outputs/analysis/latent_interpolation.png`
- `outputs/logs/vae` 和 `outputs/logs/dit`

查看 TensorBoard：

```bash
tensorboard --logdir outputs/logs
```

## 可视化解释

`denoise_grid.png` 展示同一批噪声 latent 在 DDIM/DDPM 采样过程中的多个时间点，左侧更接近噪声，右侧逐步清晰。

`attention_focus.png` 取 DiT 最后一层 attention，平均 batch/head/query 后映射回 `7x7` latent 网格，用于观察模型在当前样本上更关注哪些 latent 位置。

`latent_heatmap.png` 展示 VAE latent 每个通道的平均绝对激活和方差分布；`latent_heatmap_class_norms.png` 展示不同 Fashion-MNIST 类别的平均 latent norm。

`latent_interpolation.png` 选取测试集中两个不同类别样本，在 VAE latent 空间线性插值后逐步 decode，观察 latent 空间的连续性。

## 验证建议

先运行：

```bash
python scripts/run_all.py --config configs/quick.yaml
```

确认 checkpoint、PNG、TensorBoard 日志都生成后，再启动 full 配置。训练开始时脚本会打印 CUDA 设备名、PyTorch 版本和是否回退到 CPU。
