# 第 8 轮｜卸载控制税，但预测模型仍未稳定击穿 Rx-Multiscale

**主闸门未通过，暂缓锚点与 PAN。** 在 DAVIS-val 30 段全长、1,999 帧、3 个配对噪声种子、CBR=1/128、AWGN 10 dB 下，稀疏带内控制版本 `SparseControl` 相对第 7 轮同协议 `Rx-Multiscale` 只提高 **+0.201 dB**，视频级 bootstrap 95% 区间为 **[−0.004, +0.454] dB**，25/30 段胜出；没有达到预设的均值 > +0.5 dB 且区间下界 > 0 的验收标准。无显式控制的 `ImplicitPredictive` 反而低 **−0.622 dB**，说明“把控制槽全部还给图像载荷”并未自动转化为有效预测编码收益。

本轮所有数值来自实际运行的 [逐条评测表](metrics.csv)、[汇总表](summary.csv)、[配对 clean 表](clean.csv) 和 [闸门 JSON](gate.json)。图表统一使用英文标签：[诊断](diagnosis.png)、[clean 对比](clean.png)、[恢复曲线](recovery.png)、[突发重建](probe.jpg)。

## 8A｜严格预算与容量税

Round 8 保持逐帧总符号数和总发射能量不变。以 DAVIS 评测中代表性的 480×910 帧为例：

| 项目 | 数值 |
|---|---:|
| 总复符号数 `K=ceil(3HW/128)` | 10,238 |
| 稀疏控制槽 `S`（stride=2） | 227 |
| 图像载荷槽 `K−S` | 10,011 |
| 控制槽占符号 | 2.217% |
| 控制槽占总能量 | 4.434% |
| 载荷逐槽能量系数 | 0.977325（幅度系数 0.9886）|
| 载荷等效 SNR 变化（10 dB 基准） | −0.100 dB |

控制槽使用 I/Q 两个分量的 ±1 符号，因此每个控制槽消耗 2 个单位能量；载荷通过 `sqrt((K−2S)/(K−S))` 缩放，严格把总能量保持在 `K`。若只把剩余载荷槽和载荷功率代入 `K·log2(1+SNR)` 作为**图像载荷容量代理**，该版本约保留 96.93%，即代理损失约 3.07%；这不是把控制信息价值计入后的 Shannon 总容量定理，只用于解释预算代价。

所有评测行都记录 `uses`、`min_energy`、`max_energy`；本轮实际输出满足每帧 `uses=K` 且能量等于 `K`（浮点容差 2e−5）。`ImplicitPredictive` 不使用显式控制槽，全部 `K` 个槽用于条件残差，但仍严格使用同一预算。

## 8B｜两条路线与冻结筛查

- `SparseControl` 保留第 7 轮 RGB 域运动/尺度控制，将控制网格从 stride=1 降到 stride=2；480×910 的控制槽从 843 降到 227，节省显式控制税，但仍保留带内控制的可解码布局。
- `ImplicitPredictive` 删除显式运动与尺度控制，发送端和接收端只使用本地因果重建参考，将所有槽位交给图像条件残差；它不接收真实擦除、噪声或接收端状态。
- 两者从同一份第 7 轮预测权重初始化，前 3,000 步用 4 帧展开，后 3,000 步用 8 帧展开，clean/AWGN 10 dB、AdamW、梯度裁剪。

冻结筛查只用于路线选择，不作为最终证据。12 个开发片段的平均 PSNR 为：

| 变体 | 平均 PSNR | 槽数 / 能量 |
|---|---:|---:|
| `SparseControl` | 24.82 dB | 1,536 / 1,536 |
| `SparseControlNoScale` | 24.69 dB | 1,536 / 1,536 |
| `ImplicitPredictive` | 23.65 dB | 1,536 / 1,536 |
| `ImplicitNoDetail` | 23.33 dB | 1,536 / 1,536 |

训练监测末步为 `SparseControl` 25.201 dB、`ImplicitPredictive` 24.754 dB；这与全长 DAVIS 结果并不等价，最终排名以未见验证视频为准。完整日志见 [SparseControl.csv](SparseControl.csv)、[ImplicitPredictive.csv](ImplicitPredictive.csv) 和 [screen.csv](screen.csv)。

## 8C｜全长 clean 决断

视频级配对基线来自[第 7 轮](../07/summary.csv)的 `Rx-Multiscale`：**27.0501 dB / 0.9160 MS-SSIM**。Round 8 结果如下：

| 方法 | clean PSNR | clean MS-SSIM | 相对 Rx PSNR | 95% 配对区间 | 胜出视频 |
|---|---:|---:|---:|---:|---:|
| `Rx-Multiscale`（Round 7） | 27.050 | 0.9160 | — | — | — |
| `SparseControl` | 27.251 | 0.9217 | +0.201 | [−0.004, +0.454] | 25/30 |
| `ImplicitPredictive` | 26.428 | 0.8976 | −0.622 | [−0.886, −0.308] | 4/30 |

`SparseControl` 的平均优势不是由单个极端视频造成，但其置信区间仍跨过 0，且均值距离 +0.5 dB 门槛约 0.299 dB。`ImplicitPredictive` 的失败说明：在当前骨干和训练协议下，去除显式控制后，接收端无法从无尺度的全预算条件残差中稳定恢复同等质量；“零控制税”不等于“零条件失配”。

## 8D｜空间能量聚焦诊断

[空间能量表](power.csv)按光流强度的上四分位和下四分位，将有效载荷 token 分为高运动区与低运动区。平均结果为：

| 指标 | 高运动区 | 低运动区 | 高 / 低 |
|---|---:|---:|---:|
| 光流强度 | 13.0478 | 8.3210 | 1.568 |
| token payload 能量 | 1.024717 | 0.964217 | 1.063 |
| 能量比（逐帧统计后平均） | — | — | **1.100679** |

因此确实观察到运动区有更多发射能量，但只有约 **1.10×**，不是“静态背景能量接近 0、运动前景成倍聚焦”。当前 `SparseControl` 的 `PowerNorm` 仍主要是全局载荷归一化；现有编码器没有显式学习到足够强的空间功率重分配。该诊断只说明相关性和幅度，不能证明空间功率聚焦带来 PSNR 因果增益。

## 8E｜突发擦除恢复与漂移

受控 probe 在全部 30 段视频上固定注入 4 帧或 8 帧连续擦除，并按每帧 clean 配对计算“绝对 PSNR / clean 减 probe 掉分”。

| 探针 / 方法 | +1 | +2 | +4 | +8 |
|---|---:|---:|---:|---:|
| probe4 / `SparseControl` | 20.128 / 7.296 | 22.559 / 4.788 | 25.630 / 1.778 | 27.148 / 0.136 |
| probe4 / `ImplicitPredictive` | 20.202 / 6.343 | 22.672 / 3.840 | 25.385 / 1.119 | 26.380 / 0.053 |
| probe8 / `SparseControl` | 18.720 / 8.721 | 21.381 / 5.950 | 24.927 / 2.358 | 27.041 / 0.198 |
| probe8 / `ImplicitPredictive` | 18.851 / 7.648 | 21.560 / 4.878 | 24.831 / 1.602 | 26.411 / 0.092 |

两种新模型都表现出真实的多帧开环漂移：probe8 的第 1 个成功帧分别掉 8.721 / 7.648 dB，第 4 个成功帧仍掉 2.358 / 1.602 dB，到第 8 个成功帧才接近恢复。`SparseControl` 的 clean 画质更好，但其突发后早期恢复反而不优于 `ImplicitPredictive`，说明当前带内运动/尺度控制主要帮助稳态重建，并没有解决参考失配和长突发恢复问题。

## 诊断结论与下一步

1. **本轮正结果。** 将 stride=1 控制降到 stride=2 后，`SparseControl` 相对 `Rx-Multiscale` 从第 7 轮的 −0.088 dB 提升到 +0.201 dB，同时保留 25/30 段胜出；这证明卸载显式控制税确实有收益，但收益不足以宣称预测红利已被打穿。
2. **本轮负结果。** 完全去除控制槽并没有胜出，反而退化 −0.622 dB；当前条件残差、接收端本地参考和空间骨干之间仍存在明显尺度/分布失配。
3. **空间功率假设暂未成立。** 运动区能量仅约 1.10×，不能把“预测编码会自动集中功率”写成已验证机制。
4. **漂移问题仍在。** 8 帧突发的 +4 位置仍有 1.602–2.358 dB 掉分，说明后续锚点仍有机制价值，但应先把锚点放在已经通过 clean 闸门的预测骨干上，而不是用本轮失败的隐式条件编码直接堆叠。

因此本轮**不启动锚点和 PAN**。第 9 轮若继续沿主线，优先级应是：在 `SparseControl` 的预算框架内做低频/尺度与高频细节解耦，或者设计不增加旁路的条件归一化/多尺度上下文；同时保留本轮 `ImplicitPredictive` 作为严格负对照。任何新设计都必须重新通过零反馈、逐帧等符号/等能量和配对长视频评测。

## 复现入口

环境：Windows、RTX 5060 Ti 16 GB、Python 3.11、PyTorch 2.14.0+cu130、BF16。数据集从仓库根目录 `datasets/` 解析，权重和输出不入 Git。

```sh
python -m experiments.screen_round8
python -m experiments.train_round8
python -m experiments.power_round8
python -m experiments.eval_round8
python -m experiments.report_round8
python -m unittest discover -s tests -v
```

新增单测 4 项；与既有测试合计 **20/20 通过**。本轮实现位于 [compensated.py](../../anchorjscc/compensated.py)，零反馈/预算契约见 [test_round8.py](../../tests/test_round8.py)，评测协议见 [protocol.md](protocol.md)。