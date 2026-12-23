# 第 8 轮｜容量税卸载与全预算条件编码

固定 CBR=1/128、AWGN 10 dB、DAVIS split、空间父权重和训练种子。SparseControl 保留第 7 轮 RGB 运动/尺度控制，但控制网格 stride=2；480×854 为 199 控制槽，占 2.07% 符号、4.15% 总能量，其余预算给图像载荷。ImplicitPredictive 删除所有显式控制槽，K 个槽全部是图像残差，发送和接收端用本地重建因果条件。两者均从第 7 轮 Predictive-JSCC 同一权重初始化，clean 训练 6,000 步，前 3,000 步 4 帧、后 3,000 步 8 帧，batch=16/frames，末步评测。

冻结筛查只用于路线选择，不作为最终证据。最终评测沿用第 7 轮：30 段 DAVIS-val、1,999 帧、605/606/607 + 1000×视频序号、clean/probe4/probe8、视频等权、10,000 次 bootstrap。主闸门是相对 Rx-Multiscale clean 平均 >0.5 dB 且 95% 视频配对区间下界 >0；无论结果如何不引入锚点或 PAN。
