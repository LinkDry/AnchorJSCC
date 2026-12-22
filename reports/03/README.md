# 第 3 轮｜真实视频预测红利决断实验（受数据下载阻塞）

2026-12-22 · 工程代码已完成，短视频过拟合链路已跑通；**目标性结论尚未形成**。

## 结论先行

本轮没有把四组方法包装成顶会级结果。当前可用真实视频只有 DAVIS `bear` 的 4 帧（`datasets/DAVIS/JPEGImages/480p/bear/00000.jpg`–`00003.jpg`）。按用户要求尝试把官方 `DAVIS-2017-trainval-480p.zip` 下载到 `G:\AnchorJSCC\datasets`，截至本轮结束单流速度约 60–170 KB/s，50 秒仅得到约 3.18 MB / 794.1 MB，已停止；G 盘未形成可用全集。因而本轮只能做：

- 4 帧真实图像上的短过拟合与 BF16 反向自检；
- 以这 4 帧重复 8 次构成 32 帧压力序列的接口级 paired 评测；
- 验证 CBR=1/24、1/48、严格等功率和零反馈代码路径。

不能据此回答“Pure-Predictive 相对 Rx-Temporal 多出多少 dB”，也不能回答真实长视频突发擦除下锚点是否稳态占优。报告中的 PSNR / MS-SSIM 均标记为 **smoke-only**，不进入论文主表。

## 1. 已完成的四组代码路径

四组方法共享同一个从零初始化的 `SwinJSCC-Small` 空间骨干、同一 `draw_trace` / `transmit` 物理信道、同一总符号数和总能量：

| 方法 | 当前实现 | 说明 |
|---|---|---|
| `Framewise-Freeze` | 逐帧编码，擦除帧输出零 | 未使用历史重建；作为最小冻结基线 |
| `Framewise+Rx-Temporal` | 逐帧发送，接收端因果 `Conv1d` | 只沿接收帧序列处理重建，不读发送端状态 |
| `Pure-Predictive` | 发送当前帧与上一源帧的因果差；接收端累加上一帧重建 | 已修复标签泄漏，接收端不使用真实上一帧 |
| `AnchorJSCC-Proto` | 当前帧绝对表征与上一帧重建的固定 50/50 融合代理 | **不是最终双流锚点**；当前只用于验证接口与递推风险 |

重要限制：当前 `AnchorJSCC-Proto` 还没有在符号级显式拆分锚点/创新两路，因此不能称为完整 AnchorJSCC。下一轮必须把固定切分落实到编码符号槽位，并验证每一帧双流之和仍为同一 K。

## 2. 短过拟合结果（仅工程烟测）

每个方法、每个 CBR 训练 30 步，种子 103，10 dB、无擦除，单个 4 帧真实裁剪，AdamW `2e-4`。`initial/final/final10` 是训练损失，不是泛化结果。

| CBR | 方法 | 初始 MSE | 最后 MSE | 最后10步均值 |
|---|---|---:|---:|---:|
| 1/24 | Framewise-Freeze | .07901 | .03407 | .03418 |
| 1/24 | Framewise+Rx-Temporal | .11663 | .10549 | .10657 |
| 1/24 | Pure-Predictive | .33652 | .17627 | .18444 |
| 1/24 | AnchorJSCC-Proto | .07866 | .03406 | .03417 |
| 1/48 | Framewise-Freeze | .07927 | .03409 | .03421 |
| 1/48 | Framewise+Rx-Temporal | .11658 | .10549 | .10658 |
| 1/48 | Pure-Predictive | .33565 | .17771 | .18553 |
| 1/48 | AnchorJSCC-Proto | .07900 | .03408 | .03421 |

这个结果只说明反向链路可运行。`Rx-Temporal` 在 30 步内没有学好，`Pure-Predictive` 的损失仍明显较高，不能解释为真实视频预测编码失败：数据量、训练步数、损失和方法实现都还不是论文协议。

## 3. Smoke-only paired 指标

评测用同一 4 帧循环 8 次的 32 帧序列，8 个信道种子，共 32 个事件帧。没有自然长序列运动，所以只能检查代码是否对擦除作出响应。

| CBR | 方法 | 场景 | PSNR | MS-SSIM | 恢复事件数 | 首个恢复帧 PSNR |
|---|---|---|---:|---:|---:|---:|
| 1/24 | Framewise-Freeze | 无擦除 | 16.927 dB | .2242 | — | — |
| 1/24 | Framewise-Freeze | 20% / 平均8帧 | 15.323 dB | .1984 | 4 | 12.676 dB |
| 1/24 | Framewise+Rx-Temporal | 无擦除 | 9.431 dB | .1635 | — | — |
| 1/24 | Pure-Predictive | 无擦除 | 4.714 dB | .1866 | — | — |
| 1/24 | AnchorJSCC-Proto | 20% / 平均8帧 | 15.383 dB | .2107 | 4 | 8.847 dB |
| 1/48 | Framewise-Freeze | 无擦除 | 16.921 dB | .2289 | — | — |
| 1/48 | Pure-Predictive | 无擦除 | 4.708 dB | .1859 | — | — |
| 1/48 | AnchorJSCC-Proto | 20% / 平均8帧 | 15.377 dB | .2095 | 4 | 8.844 dB |

表格中的反常现象本身是有用的工程信号：当前 `Rx-Temporal` 和 `Pure-Predictive` 训练明显不足或接口定义仍不公平，不能拿它们与冻结基线做科学排名。尤其是 `Pure-Predictive` 在无擦除时只有约 4.7 dB，说明简单像素差分 + 同一空间编解码器是严重的假阴性风险，必须转向条件潜编码，而不是继续调这个代理。

![冻结基线在 smoke burst 中的重建](Framewise-Freeze_burst.png)

![纯预测代理在 smoke burst 中的重建](Pure-Predictive_burst.png)

图像来自 seed=23、CBR=1/24、10 dB、20% 擦除、平均连丢 8 帧的循环压力序列。它们不是自然视频恢复可视化。

## 4. 已验证的工程约束

- `CBR=1/24` 在 256² 上为 8,192 个复符号/帧，`CBR=1/48` 为 4,096 个复符号/帧；两种配置均由 `uses(size, cbr_divisor)` 计算。
- 每帧 I/Q 总能量严格等于 K；不跨帧借用功率。
- 接收端预测递推使用上一帧**重建结果**，不使用真实上一帧；这是本轮修复的关键标签泄漏问题。
- 训练、评估和两条不同擦除轨迹仍共用同一发送端编码路径；已有第 2 轮的严格 `torch.equal` 发送符号测试，当前 CBR 扩展通过形状与能量检查。
- `experiments/train_round3.py`、`experiments/eval_round3.py` 和 `anchorjscc/methods.py` 是本轮新增入口。

## 5. 下一步阻塞与建议

**阻塞 1：训练数据。** 当前只拿到 4 帧；下载官方 794.1 MB DAVIS ZIP 的网络吞吐不足以在本轮完成。建议下轮继续从已有断点续传，或由本地手动准备完整 DAVIS/Vimeo-90K 子集后再启动长训练。没有至少数百个连续训练 clip，不应汇报预测红利。

**阻塞 2：方法公平性。** 需要先实现真正的条件潜编码：发送端输入 `z_t` 与 `\tilde z_t`，创新编码器输出固定 K 个符号；接收端只用上一重建状态生成预测。`AnchorJSCC-Proto` 再从同一 K 中固定拿出锚点槽位发送全局粗表征，剩余槽位发送条件创新。不能继续用当前的像素差分和图像后融合代理。

**阻塞 3：Rx 强基线。** `Framewise+Rx-Temporal` 需要在完整训练集上单独训练，并与其他方法共享同一空间骨干初始化、训练步数、信道采样和优化器预算。当前 30 步 smoke 只能证明代码可反向，不能证明它是强基线。

## 复现

数据默认从仓库根目录 `datasets/DAVIS/JPEGImages/480p/` 读取；本轮不提交数据和权重。

```powershell
$env:OMP_NUM_THREADS='4'
python -m experiments.train_round3 --steps 30
python -m experiments.eval_round3
```

本轮代码和报告会照常同步 GitHub，但这次提交的科学状态是“**真实视频决断实验未完成，工程底座与失败模式已记录**”。
