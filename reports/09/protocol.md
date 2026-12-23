# 第 9 轮｜软对齐信任与残差能量门控

固定 CBR=1/128、AWGN 10 dB、DAVIS-val 30 段全长、1,999 帧、种子 605/606/607。所有方法继承 Round-8 `SparseControl (stride=2)`，逐帧总复符号数和总能量严格等于 `ceil(3HW/128)`；最终模型保留 2×控制槽能量。`EnergyGate` 只作用在 PowerNorm 前的现有载荷 token，`SoftTrust` 只由已解码运动场计算对齐参考与中灰帧的软融合，不发送掩码、范数或附加旁路。

`EnergyGate` / `SoftTrust` 轻消融各训练 3,000 步，合并 `GateTrust` 训练 6,000 步，均从 Round-8 `SparseControl` 权重初始化。恢复曲线按固定第 12–15 / 12–19 帧受控突发统计；clean、probe4、probe8 使用相同视频和配对噪声轨迹。