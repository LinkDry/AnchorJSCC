# 第 4 轮｜真实连续 DAVIS + 条件潜编码与符号槽位锚点

2026-12-22 · CBR=1/48、AWGN 10 dB、PyTorch 2.x、RTX 5060 Ti 16 GB。

## 结论先行

本轮已经打通真实连续视频、视频级 60/30 隔离、条件潜编码接口、互斥符号槽位双流、零反馈单测和 30 段 DAVIS-val 长序列评测。但当前 500 步/方法的训练仍不足以形成“预测红利已被证明”或“锚点已经占优”的论文结论。真实结果更适合作为架构试水和下一轮训练协议的诊断：

- `Framewise + Rx-Temporal` 在当前模型上仅比 `Framewise-Freeze` 高约 0.22 dB（clean 全帧均值 12.5265 vs 12.3087 dB），但整体画质仍低，不能视为强基线已充分收敛。
- `Pure-Predictive` 在 clean 场景为 12.5025 dB，与 Rx-Temporal 基本持平；这说明条件潜编码已经避免了第 3 轮简单像素差分造成的 4.7 dB 假阴性，但尚未测出稳定的压缩红利。
- `AnchorJSCC-Fixed` / `AgeGate` 的全帧均值约 12.519 dB，和 Pure-Predictive 接近；当前锚点 25% 槽位造成的代价/收益尚未显著分离。
- AgeGate 的 `κ` 在擦除帧和非擦除帧都约为 0.50，未出现突发后的脉冲式拉升。因此本轮不能声称自适应门控已学成；需要更长训练、显式门控监督或更合适的训练损失。

## 1. 数据与协议

数据下载到外部目录 `G:\AnchorJSCC\datasets\DAVIS-HF`，不进入 Git。使用 Hugging Face `emirkisa/DAVIS-2017-480p-mp4` 的 `*_raw_24fps.mp4`：

| 项目 | 实际值 |
|---|---:|
| 连续视频 | 90 段 |
| 训练/验证 | 60 / 30 段，视频级隔离 |
| 总帧数 | 6208 |
| 总文件大小 | 149,900,883 bytes |
| 分辨率 | 480p，宽度按原视频为 854/910/1138/1152 |
| 帧率 | 24 fps |
| 训练片段 | 8 帧连续片段，随机 256×256 crop |
| 评测片段 | 30 段 val，每段最多连续 32 帧 |
| 信道 | AWGN，10 dB |
| 总预算 | CBR=1/48，逐帧固定复符号数和归一化发射能量 |
| 场景 | 0%、10%/20% GE 擦除，平均连丢 4/8 帧 |

`manifest.json` 记录了 sequence、split、文件大小、SHA256、帧数、分辨率和 FPS。数据下载器支持断点续传；镜像短暂 SSL 中断后成功续传完成 90/90 段。

## 2. 实现内容

### 2.1 显式空间潜接口

`SwinJSCC` 现在提供 `encode_latent`、`decode_latent`、`latent_to_symbols`、`symbols_to_latent` 和 `equalize_to_latent`。空间骨干和时序方法不再依赖“把视频差分当 RGB 图像再送入空间编解码器”的代理路径。

### 2.2 条件潜编码

`Pure-Predictive` 在发送端拼接当前潜特征、发送端预测潜特征和残差，由 `ConditionalInnovation` 提取创新符号；接收端只根据已接收符号和上一帧重建状态递推。没有读取真实上一帧、接收端重建或实际信道轨迹作为发送端输入。

### 2.3 真符号槽位双流

`AnchorJSCC-Fixed` 与 `AnchorJSCC-AgeGate` 使用互斥槽位：

```text
C_delta + C_anchor = C_tot
```

第一版锚点占 25% 复符号槽，创新流占 75%；锚点从当前帧潜状态的全局粗粒度池化特征产生，不依赖历史帧。两路共用同一 `transmit`，总符号数和总能量不超预算。AgeGate 由本地擦除龄、创新/锚点差异和预测不确定度驱动，并记录 `kappa.csv`。

### 2.4 强基线

`Framewise+Rx-Temporal` 改为接收潜空间的因果预测/融合器，擦除帧只使用接收端上一帧重建状态外推，不读取真实视频。

## 3. 工程验证

执行：

```text
python -m unittest discover -s tests -p test_round4_contracts.py -v
```

结果：3/3 通过。

覆盖：

- 同一视频改变两条擦除轨迹，发送符号逐元素完全一致；
- 双流符号数等于 CBR=1/48 总槽位，逐帧能量严格一致；
- 五组方法真实 MP4 前向均输出正确尺寸且无 NaN/Inf；
- 真实 MP4 单步 BF16 前向/反向烟测通过。

## 4. 全量长视频结果

以下为 30 段 DAVIS-val、每段 32 帧、每种场景同一视频级协议的全帧均值。完整逐视频结果在 `metrics.csv`，聚合表在 `aggregate.csv`。

| 场景 | Framewise-Freeze | Framewise+Rx-Temporal | Pure-Predictive | AnchorJSCC-Fixed | AnchorJSCC-AgeGate |
|---|---:|---:|---:|---:|---:|
| clean PSNR | 12.3087 | 12.5265 | 12.5025 | 12.5192 | 12.5191 |
| clean MS-SSIM | 0.3360 | 0.3384 | 0.3389 | 0.3389 | 0.3389 |
| 10% / 4 PSNR | 12.3087 | 12.5265 | 12.5025 | 12.5192 | 12.5191 |
| 10% / 8 PSNR | 12.3087 | 12.5265 | 12.5025 | 12.5192 | 12.5191 |
| 20% / 4 PSNR | 12.3087 | 12.5265 | 12.5025 | 12.5192 | 12.5191 |
| 20% / 8 PSNR | 12.3087 | 12.5265 | 12.5025 | 12.5192 | 12.5191 |

这些结果存在两个必须正视的信号：第一，擦除场景的全帧平均几乎没有拉开差距，当前解码器在低质量未充分收敛状态下对擦除帧输出趋向相似；第二，AgeGate 与 Fixed 几乎完全重合，说明门控尚未学到有效策略。它们不是“锚点无价值”的证明，而是当前训练/损失/门控设计不足的证据。

## 5. 突发恢复与可视化

恢复曲线的完整数据在 `recovery.csv`，每个点同时记录有效恢复事件数，避免把边界事件和再次擦除事件当作有效样本。图中包含第 1/2/4/8 帧恢复曲线和 AgeGate 的 `κ_t`：

![全帧 PSNR 汇总](psnr_summary.png)

![突发恢复与 AgeGate 门控](recovery_kappa.png)

代表性重建序列：

- [Framewise-Freeze 突发图](Framewise_Freeze_burst.png)
- [Pure-Predictive 突发图](Pure_Predictive_burst.png)
- [AnchorJSCC-AgeGate 突发图](AnchorJSCC_AgeGate_burst.png)

注意：500 步模型输出的绝对画质仍偏低，重建图只用于检查时序、擦除和恢复代码路径，不作为论文级视觉质量证据。

## 6. 诊断与下一步

1. **先补训练收敛，不要先加 PAN。** 500 步、batch=1、随机 8 帧 clip 的 loss 波动很大；应先固定数据采样和信道种子策略，增加有效更新量，并分别记录无擦除预训练与突发擦除微调曲线。
2. **重做门控训练目标。** 仅靠端到端重建损失没有迫使 `κ_t` 对擦除龄形成单调响应。下一轮应加入无旁路的本地 consistency/uncertainty regularizer，或用可解释的年龄先验初始化门控，再让网络微调。
3. **核查真实低 CBR 的有效容量。** 当前 `SwinJSCC-Small` 在 480p 直接跑 32 帧仍非常重；正式论文实验应先在 256×256 crop 上充分收敛，再用完整 480p 只做验证和可视化。
4. **保留当前负结果。** 目前没有证据声称 Pure-Predictive 已稳定超过 Rx-Temporal，也没有证据声称 AnchorJSCC 已超过强基线；第 5 轮应以“收敛后再判定”为目标，而不是继续扩展复杂模块。

## 复现实验入口

```text
python experiments/download_davis_hf.py --output G:\AnchorJSCC\datasets\DAVIS-HF --base-url https://hf-mirror.com
python -m experiments.train_round4 --manifest G:\AnchorJSCC\datasets\DAVIS-HF\manifest.json --output checkpoints\round4 --method all --steps 500
python -m experiments.eval_round4 --manifest G:\AnchorJSCC\datasets\DAVIS-HF\manifest.json --checkpoint-root checkpoints\round4 --report-root reports\04 --max-val 30 --max-frames 32
```