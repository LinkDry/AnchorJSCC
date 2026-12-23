# 第 9 轮｜止住极端错配，但空间注水门控没有学出功率聚焦

**本轮取得实质改善，但主闸门仍未通过。** 在 DAVIS-val 30 段全长、1,999 帧、3 个配对噪声种子、CBR=1/128、AWGN 10 dB 下，`GateTrust`（空间残差门控 + 对称软对齐信任）达到 **27.339 dB / 0.9225 MS-SSIM**，相对同协议 `Rx-Multiscale` 提升 **+0.288 dB**，视频级 bootstrap 95% CI 为 **[+0.132, +0.524] dB**，25/30 段胜出，符号检验 `p=0.000325`。CI 下界已经严格大于 0，但均值仍低于预设的 **+0.5 dB**，所以本轮不启动锚点与 PAN。

本轮实际结果见 [逐条评测](metrics.csv)、[汇总](summary.csv)、[clean 配对表](clean.csv)、[闸门判定](gate.json)、[最差五段](worst5.csv) 和 [恢复表](recovery.csv)。英文图表见 [机制诊断](diagnosis.png)、[clean 分布](clean.png)、[突发恢复](recovery.png) 与 [重建裁剪](probe.jpg)。

## 9A｜五个负异常视频与控制误码

将第 8 轮 `SparseControl` 的 clean 结果与 `Rx-Multiscale` 按视频配对后，输掉的 5 段为：

| 视频 | Round-8 相对 Rx | 平均光流 | 对齐 MAE | 残差 RMS | PowerNorm 前 token 能量 CV |
|---|---:|---:|---:|---:|---:|
| `shooting` | −1.105 dB | 29.40 | .0849 | .1471 | 1.478 |
| `motocross-jump` | −.973 dB | 27.29 | .0719 | .1307 | 1.529 |
| `scooter-black` | −.417 dB | 17.30 | .1078 | .1795 | 1.533 |
| `drift-straight` | −.166 dB | 24.94 | .0847 | .1424 | 1.307 |
| `bike-packing` | −.074 dB | 2.51 | .0450 | .1170 | 1.495 |

完整逐视频诊断在 [video_diagnosis.csv](video_diagnosis.csv)。大位移确实集中出现在最差视频，但 `bike-packing` 是低运动、轻微负收益，说明“只按光流大小判定错配”并不充分；对齐 MAE 与残差 RMS 也没有单一阈值能解释全部异常。

`SparseControl` 的 PowerNorm 前选中 token 能量跨空间波动明显（最差视频 CV 约 1.31–1.53），但经过整帧归一化后有效载荷 token 能量被压到约 0.979，空间差异主要被抹平。第 8 轮 clean、10 dB、2×控制能量的控制位 BER 为 **7/2,411,838 = 2.90×10⁻⁶**，远低于重建所需，支持“2×控制保护过度”的判断；本轮最终排名仍保留 2×控制功率，避免把功率变量和结构变量混在主结论中。原始诊断见 [control.csv](control.csv) 与 [diagnosis.csv](diagnosis.csv)。

## 9B｜精准改造

本轮在 `SparseControl (stride=2)` 基础上加入两个可开关模块，均不发送掩码、范数或额外旁路信息：

1. **EnergyGate。** 发送端从未归一化的 RGB 预测残差提取 `H/16×W/16` 的轻量卷积门控，作用在 PowerNorm 之前的选中潜 token 上；门控只改变现有符号的空间幅度，整帧 PowerNorm 仍把总能量固定为 `K`。
2. **SoftTrust。** 发送端与接收端共享同一个由已解码运动场计算的局部信任图，将对齐参考与中灰帧软融合。它只读当前/过去帧和已解码控制符号，不读取实际擦除、噪声、接收端状态或未来帧，因此保持零反馈。

轻消融训练从第 8 轮收敛权重初始化：`EnergyGate` 和 `SoftTrust` 各 3,000 步，`EnergyGate+SoftTrust` 6,000 步；最终 `GateTrust` 使用 2×控制功率。曾试跑 1.25×控制功率的合并模型，前 2,000 步监测 PSNR 约 25.11 dB，明显低于 2×版本的同阶段水平，故停止该混杂变量实验，不将其纳入最终排名。

| 方法 | clean PSNR | clean MS-SSIM | 相对 Rx | 95% CI | 胜出 | 相对 Round-8 SparseControl |
|---|---:|---:|---:|---:|---:|---:|
| `Rx-Multiscale`（Round 7） | 27.050 | .9160 | — | — | — | — |
| `SparseGate` | 27.268 | .9218 | +.218 | [.019, .470] | 25/30 | +.017 |
| `SoftTrust` | 27.279 | .9209 | +.229 | [.078, .456] | 25/30 | +.028 |
| `GateTrust` | **27.339** | **.9225** | **+.288** | **[.132, .524]** | **25/30** | **+.088** |

三个变体均保留了第 8 轮的 25/30 胜率；`GateTrust` 的主要价值是把负异常视频的尾部止住，而不是把所有视频都均匀抬高。完整配对结果在 [gate.json](gate.json) 和 [clean.csv](clean.csv)。

## 最差五段止血效果

下表使用同一视频、同一配对噪声种子，比较 Round 8 `SparseControl` 与本轮 `GateTrust` 相对 `Rx-Multiscale` 的增益：

| 视频 | Round-8 | GateTrust | 改善 |
|---|---:|---:|---:|
| `shooting` | −1.105 | −.334 | +.771 dB |
| `motocross-jump` | −.973 | −.261 | +.712 dB |
| `scooter-black` | −.417 | −.180 | +.236 dB |
| `drift-straight` | −.166 | −.068 | +.098 dB |
| `bike-packing` | −.074 | −.002 | +.072 dB |

五段全部改善，但只有 `bike-packing` 基本回到持平；`shooting`、`motocross-jump`、`scooter-black` 仍未超过 Rx。这说明软回退有效止血，却不是足以消除强错配的完整条件帧内编码。

## 空间功率聚焦：假设仍未被验证

[空间能量表](power.csv)按光流上四分位和下四分位统计有效载荷 token：

| 变体 | 高运动区 token 能量 | 低运动区 token 能量 | 高/低能量比 |
|---|---:|---:|---:|
| `SparseGate` | 1.0251 | .9641 | 1.1019 |
| `SoftTrust` | 1.0263 | .9631 | 1.1022 |
| `GateTrust` | 1.0266 | .9631 | **1.1034** |

相比第 8 轮约 `1.1007×`，门控后仍只有约 `1.10×`。因此当前 EnergyGate 没有学出预期的 `2×–5×` 空间注水；更可能的解释是：门控梯度在全局 PowerNorm 和稀疏选槽之后非常弱，训练后的门控接近恒等映射。不能把“空间功率聚焦”写成已证实机制。

## 突发恢复

| 探针 / 方法 | +1 | +2 | +4 | +8 |
|---|---:|---:|---:|---:|
| probe4 / `SparseGate` | 20.140 / 7.297 | 22.581 / 4.780 | 25.657 / 1.768 | 27.174 / .135 |
| probe4 / `SoftTrust` | 21.334 / 6.150 | 24.309 / 3.084 | 26.798 / .628 | 27.301 / .026 |
| probe4 / `GateTrust` | 21.180 / 6.349 | 23.924 / 3.515 | 26.512 / .944 | 27.343 / .055 |
| probe8 / `SparseGate` | 18.730 / 8.727 | 21.402 / 5.944 | 24.955 / 2.355 | 27.058 / .196 |
| probe8 / `SoftTrust` | 20.114 / 7.330 | 23.451 / 3.908 | 26.447 / .879 | 27.277 / .031 |
| probe8 / `GateTrust` | **19.858 / 7.638** | **22.832 / 4.583** | **26.037 / 1.361** | **27.300 / .074** |

`SoftTrust` 的恢复拖尾最短，`GateTrust` 的 clean 画质最高但恢复略逊于单独 SoftTrust；这表明两项机制的收益并非简单相加。所有模型仍存在真实的多帧漂移，尤其 probe8 的 +4 帧仍有 .879–2.355 dB 掉分。

## 结论与下一步

- **已验证。** 软对齐信任可以显著改善第 8 轮的五个负异常视频；`GateTrust` 相对 Round 8 提升 +.088 dB，并把 `shooting` / `motocross-jump` 的倒扣分别缩小 .771 / .712 dB。
- **未验证。** 未归一化残差门控没有带来可观的空间能量聚焦；全局 PowerNorm 仍是主要瓶颈。
- **主闸门仍未过。** `GateTrust` 的 CI 已严格为正，但均值 +.288 dB 距离 +.5 dB 仍有 .212 dB；不能据此提前迎回 AnchorJSCC 盲锚点。
- **下一步建议。** 不再继续堆叠同类 token 幅度门控。若继续第 10 轮，优先做“低频结构锚点/高频细节残差”的显式预算消融，或者在编码器内部引入不依赖旁路的增益保持归一化；`SoftTrust` 作为恢复强基线，`GateTrust` 作为 clean 强基线，`SparseGate` 作为能量门控负对照。

## 复现入口

环境：Windows、RTX 5060 Ti 16 GB、Python 3.11、PyTorch 2.14.0+cu130、BF16。数据集从仓库根目录 `datasets/` 解析，权重和缓存不入 Git。

```sh
python -m experiments.diagnose_round9
python -m experiments.train_round9 SparseGate
python -m experiments.train_round9 SoftTrust
python -m experiments.train_round9 GateTrust
python -m experiments.eval_round9
python -m experiments.power_round9
python -m experiments.report_round9
python -m unittest discover -s tests -v
```

新增 3 项单测；与既有测试合计 **23/23 通过**。核心实现见 [compensated.py](../../anchorjscc/compensated.py)，评测协议见 [protocol.md](protocol.md)。