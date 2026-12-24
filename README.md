# AnchorJSCC

面向单向无线视频的联合信源信道编码研究。我们要验证：没有 ACK、不能临时增加带宽和功率时，逐帧挪出一部分符号发送只依赖当前帧的低维锚点，能否缩短突发擦除后的失步时间，且不损害正常段画质？

**研究边界**：先在简化动力学中隔离漂移和恢复，再用 PyTorch 2.x 从头训练逐帧 SwinJSCC 与视频对照。理论有界性、高清重建和下游感知收益都需要单独验证。

## 工程约定

- `anchorjscc/`：可复用的信源、信道和收发模块；`experiments/`：复现实验入口与配置。
- `reports/`：中文阶段记录、可追溯小表和图。每帧发射能量在实验入口直接校验。
- 数据集统一放在仓库根目录的 `datasets/`，权重与训练输出分别放在 `checkpoints/`、`outputs/`。这些目录均由 Git 忽略。具体约束见 [AGENTS.md](AGENTS.md)。

## 进展

- 第 15 轮：[有限码长实传、统一衰落适配与论文图表](reports/15/README.md) · 16-QAM + 1/2 LDPC 在 5 dB 实测全部失帧，10/15 dB 未观测坏块。Rayleigh 10 dB + GE20/8 仅修复 OneShot 控制位可追回 1.250 / 2.367 dB，但等配方适配后仍比 Rx 低 0.976 / 1.396 dB（DAVIS / UVG）。

- 第 14 轮：[断链时长、外部对照与跨信道边界](reports/14/README.md) · 冻结权重。UVG 540p 从 Probe4 到 Probe32，OneShot 相对 Soft-Synth 的首帧增益提高 0.568 dB（7/7），但长探针绝对增益区间跨零。1080p Clean 相对 Rx +1.655 dB，相对 Soft-Synth −0.103 dB。Rayleigh 10 dB + GE20/8 下预测路径明显落后 Rx。

- 第 13 轮：[等容量对照、单次重置交互与接收帧尾画质](reports/13/README.md) · 冻结 OneShot-Reset 与 Soft-Synth。DAVIS GE20/4、20/8 全帧相对 Soft-Synth −0.004 / −0.013 dB，最差 5% 接收帧 +0.512 / +0.484 dB。UVG96 540p 全帧超过 Rx，但相对 Soft-Synth 尾画质反向，不能主张跨集双赢。
- 第 12 轮：[纯传感重置、共享投影与 UVG 跨集摸底](reports/12/README.md) · DAVIS 主档 Shared 27.1545 dB，较 Soft16 的 Clean 税 0.0605 dB。仅恢复首帧弱回填可改善两个探针，但四组 GE 仍落后 Soft16 0.018–0.041 dB。UVG 540p × 96 零微调，Shared Clean 较 Rx +0.934 dB、较 Soft16 −0.044 dB；预测收益不能归为锚点收益。
- 第 11 轮：[盲锚点成本拆解与陈旧参考重置](reports/11/README.md) · 1.04% 锚点 Reset1 达到 27.123 dB，较 Soft16 的 Clean 税降到 0.092 dB；相对 Rx 为 +0.073 dB，区间跨零。Probe8 首帧比 Soft16 高 0.850 dB，但 Probe4 前四帧累计低 0.523 dB·帧，四组 GE 全帧仍低 0.038–0.066 dB。未通过联合验收。
- 第 10 轮：[低频盲锚点与随机 GE 全帧评测](reports/10/README.md) · DAVIS-val 全长、1/128、10 dB。4.17% 锚点 LF4 的 Probe8 恢复首帧比等训练零锚点 Soft16 高 1.079 dB，但 Clean 低 0.418 dB。LF4 Clean 26.797 dB，四组 GE 全帧比 Rx-Multiscale 低 0.341–0.508 dB；未通过联合验收。
- 第 9 轮：[软对齐信任与残差能量门控](reports/09/README.md) · `GateTrust` clean 27.339 dB，相对 `Rx-Multiscale` +0.288 dB，95% CI [+0.132, +0.524]，25/30 段胜出；CI 已过 0 但均值未过 +0.5 dB。五个 Round-8 负异常视频全部改善，最差两段分别止血 +0.771 / +0.712 dB；空间能量比仍约 1.10×，未启动锚点与 PAN。
- 第 8 轮：[卸载控制税与全预算条件编码](reports/08/README.md) · 1/128、10 dB、DAVIS-val 30 段/1,999 帧/3 种子。`SparseControl` clean 27.251 dB，相对同协议 `Rx-Multiscale` +0.201 dB，95% 视频配对区间 [−0.004, +0.454]，25/30 段胜出，未过 +0.5 dB 闸门；`ImplicitPredictive` −0.622 dB。运动区/静态区载荷能量比 1.10×，probe8 第 4 个成功帧仍掉 2.358 dB；未启动锚点与 PAN。
- 第 7 轮：[运动补偿、带内尺度与多尺度接收](reports/07/README.md) · 1/128、10 dB，预测组 clean 26.962 dB，比第 6 轮 Pure 高 0.939 dB，但相对同轮多尺度 Rx（27.050 dB）为 −0.088 dB，区间跨零。连丢 8 帧后第 4 帧仍掉 2.467 dB；未过预测收益门槛，未做锚点与 PAN。
- 第 6 轮：[低码率预测红利与漂移](reports/06/README.md) · 1/128、10 dB，clean 逐帧 / Rx / Pure 为 26.462 / 26.504 / 26.023 dB。Pure 置零发送历史掉 4.897 dB，但比 Rx 低 0.481 dB；连丢 8 帧后第 4 帧仍掉 1.255 dB。未过预测收益门槛，未启动 6C。
- 第 5 轮：[空间坍塌排查与突发恢复对照](reports/05/README.md) · DAVIS-val 30 段 1,999 帧、1/48、10 dB，五种子 clean 逐帧 28.978 dB，Pure 比 Rx 高 0.012 dB；20%/8 下 AgeGate 比 Pure 低 0.636 dB。受控连丢 8 帧后 Fixed 首帧比 Pure 高 0.997 dB，未转为全程收益。
- 第 4 轮：[真实连续 DAVIS + 条件潜编码与符号槽位锚点](reports/04/README.md) · 历史试跑：模型近常数输出、Freeze 未真正冻结，勿用于方法排名，见第 5 轮纠正。
- 第 3 轮：[真实视频预测红利决断实验（受数据下载阻塞）](reports/03/README.md) · 当前完成 4 帧 DAVIS 过拟合烟测和四方法接口；尚无可报告的长视频预测红利结论。
- 第 2 轮：[压缩态补验与 PyTorch 视觉底座](reports/02/README.md) · [选点结果](reports/02/selection.csv) · [GPU 实测](reports/02/gpu.csv)
  - 32 维 → 4 复符号，10 dB、10% 擦除、平均连丢 8 帧、锚点占半：稠密锚相对固定截维降低 62.82% 全帧 MSE，但相对轮换截维仅降低 1.21%。16 个有擦除设定中，验证集选点未在测试均值上超过逐帧滤波端点。
  - RTX 5060 Ti：Small / Base 的 BF16 单帧 256² 前反向为 43.12 / 72.61 ms，1080p 前向为 199.61 / 305.80 ms（AWGN）。零反馈、信道预算、奇数尺寸三项单测通过；未训练画质模型。
- 第 1 轮：[中文报告与图表](reports/01/README.md) · [实验前协议](reports/01/protocol.md) · [全部 93 组结果](reports/01/summary.csv)

## 复现第 1 轮

在仓库根目录、独立 Python 3.11 环境执行（CPU 即可，重跑会覆盖该轮同名结果）：

```sh
python -m pip install -r requirements-sim.txt
python -m experiments.round1
python -m experiments.plot_round1
```

只复绘已提交的数据时，跳过 `experiments.round1`。配置与种子在 [实验入口](experiments/round1.py)，收发与信道在 [toy.py](anchorjscc/toy.py)。
