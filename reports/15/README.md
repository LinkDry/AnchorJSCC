# 第 15 轮｜实码悬崖、深衰落控制失效与论文图表

**结论：保留“严格预算下的突发恢复与尾画质权衡”，不主张全信道领先。** 固定 10 dB 设计的 x265 + LDPC 在 5 dB 发生实测译码悬崖；OneShot 的 AWGN Clean 从 10 降至 5 dB，DAVIS / UVG 只下降 2.258 / 2.638 dB。但平坦块衰落下，仅修复控制符号就能追回 1.250 / 2.367 dB；同配方训练 1,000 步只追回 0.442 / 1.019 dB。接收端重置不能替代控制流保护。

冻结第 13 轮架构与原权重，适配仅写独立副本。DAVIS-val 30 段 1,999 帧，UVG96 7 段 672 帧（1080p 原图 2×2 均池化至 540p），全长、逐视频均权，含启动与丢帧；沿用第 14 轮跨信道 **单配对种子** 605 + 1000 × 数据集内序号，不能与三种子主表混算。Clean 只表示无 GE，仍有物理层噪声。Probe8 遮挡零基 11–18。GE20/8 的 20% 与 8 是长期目标，不是逐段硬配额。区间按视频配对差重采样 10,000 次，seed 50，未校正多重比较，不包含训练随机性。

## 15A｜逐帧实码传输，而非容量开关

|数据 / 方法|Clean 5|10|15|GE20/8 5|10|15|
|---|---:|---:|---:|---:|---:|---:|
|DAVIS x265-IDR|12.614|25.800|25.800|12.614|23.670|23.670|
|DAVIS x265-Inter|12.614|24.985|24.985|12.614|21.525|21.525|
|DAVIS Rx-Multiscale|25.212|27.052|27.342|23.141|24.636|24.875|
|DAVIS Soft-Synth|24.940|27.223|27.566|22.831|24.585|24.852|
|DAVIS OneShot-Reset|24.897|27.155|27.493|22.793|24.565|24.831|
|UVG x265-IDR|11.746|26.801|26.801|11.746|25.985|25.985|
|UVG x265-Inter|11.746|26.352|26.352|11.746|24.353|24.353|
|UVG Rx-Multiscale|26.398|27.324|26.589|25.582|26.697|26.270|
|UVG Soft-Synth|25.639|28.260|28.513|24.866|27.098|27.326|
|UVG OneShot-Reset|25.570|28.208|28.462|24.695|27.033|27.279|

单位为全帧 PSNR（dB）。[跨信道表，含 MS-SSIM](channels.csv) · [逐视频](separation.csv) · [逐帧能量、QP、码长与坏块](packets.csv) · [物理层汇总](phy.csv) · [失效链](plc.csv)

![AWGN and Rayleigh](paper_figs/fig_snr_cliff.png)

**物理层。** K = ceil(3HW/128) 个复符号，能量 K。用 [WLAN 校验矩阵](https://github.com/tavildar/LDPC/blob/master/LdpcC/WiFiLDPC.h) H_1944_1_2，提升因子 81，(1944,972) QC-LDPC，Gray 16-QAM，标称 2 信息 bit/use，非 5G、非完整 WLAN 协议栈。每帧独立 B = floor(K/486) 块，AU 上限 floor(972B/8) − 6 字节，含 x265 头；另收 16 位字节长度与 32 位 CRC，补齐至 972B 位。按帧时钟固定白化（与信道随机数无关），实际系统编码，逐码字验校验子，余下 K−486B 个符号用常量填满，全帧统一归一化；接收端不获归一化系数，按标称星座 max-log 软解调，归一化 min-sum 系数 0.8，最多 20 轮，校验通过可提前停。CRC 决定收包，源比特只做离线核验，不反馈。理想同步 AWGN，无额外导频或重传。与 JSCC 共用标准正态抽样及 GE，先在无擦除信道译码，再回放同一擦除掩码。矩阵文件仅按摘要读取数字，不编译其代码。

例：480×910 的 K=10,238，21 块，20,412 信息位，最多 2,545 AU 字节；540×960 的 K=12,150，25 块，24,300 位，3,031 字节。全数据加权信息率为 1.926 / 2.000 bit/use。复 AWGN 容量 log₂(1+SNR) 在 5/10/15 dB 为 2.057 / 3.459 / 5.028 bit/use，**5 dB 并非容量公式判死**。每种编码每档 DAVIS 38,399、UVG 16,800 块，5 dB 所有块出错、所有帧 CRC 失败，10/15 dB 均未观察到坏块。无可用首帧则显示 0.5 灰底。三点只能证明此固定调制编码配置存在断崖，不能定位精确门限、证明零误码或排除更低码率自适应方案。

**视频层。** PyAV 16.1.0 / libx265，YUV420p、veryfast、zerolatency，无 B 帧和前视。IDR 每帧独立；Inter 为闭合 GOP 最长 16、单参考 P。IDR 从 QP 38 起按已编码大小因果重试，必要时半分辨率；P 沿用 GOP 的 QP，超限改发可容纳的 IDR，绝不借用下帧预算。所有帧都有可发送 AU。零前视不等于限时硬件实时；编码重试计入实现代价。接收端仅在完整参考链下使用 HEVC 解码结果，否则冻结到下一次成功 IDR；不是残缺参考下的容错解码。10 dB GE 擦除 424 / 149 帧，Inter 再阻断 276 / 129 个本可收包的后继帧，IDR 无此损失。

**不能把 Inter 的全部劣势归因于漂移。** 其实际 AU 利用量只有 0.462 / 0.264 bit/use，显著低于 IDR 的 1.742 / 1.821；沿用关键帧 QP 导致 P 帧大量填充。两组都付足 K，但这里是保守固定 QP 与冻结策略，不是最优 VBV 或 HEVC 上界。10 dB 下没有复现预期的互有胜负；第 14 轮的理想 3K 参照仍单列，不能用其 10 dB 质量和本轮 5 dB 结果拼曲线。UVG Rx 在 15 dB 也并非单调变好。

## 15B｜控制误码与统一适配

帧内共享一个单位均方复 Rayleigh 系数，接收端理想 CSI、MMSE 均衡。显式运动和尺度位用 I/Q 符号正负判决，控制每复符号能量 2，已从整帧扣除。冻结 GE20/8 全部 111 条同轨迹 PSNR 与第 14 轮最大差小于 10⁻⁷ dB。下表 BER 仅计非擦除帧、按位汇总；深衰落定义 |h|² < 0.1。

|冻结 OneShot|成功接收帧|运动 BER|尺度 BER|深衰落帧|深衰落错误位 / 全错误位|理想控制增益 dB [95% CI]|
|---|---:|---:|---:|---:|---:|---:|
|DAVIS|1,575|2.209%|2.392%|153|10,599 / 14,010|+1.250 [1.011,1.509]|
|UVG|523|2.095%|2.326%|40|4,323 / 6,210|+2.367 [1.783,2.993]|

只在接收端回放中替换控制段，锚点、创新、历史起点和擦除完全相同，允许后续状态自然变化。**理想控制仅诊断，不参与排名**。OneShot 达到 23.510 / 25.588 dB，分别比冻结 Rx 高 0.118 / 0.449 dB；Soft 也追回 1.261 / 2.416 dB。两组都受累于显式控制；该干预覆盖了整个均值缺口，但含递推交互，不宜说成可加分解或把控制位当作免费旁路。

|数据 / 方法|冻结 Clean|Probe8|GE20/8|适配 Clean|Probe8|GE20/8|
|---|---:|---:|---:|---:|---:|---:|
|DAVIS Rx|25.471|24.296|23.392|25.808|24.587|23.678|
|DAVIS Soft|24.166|23.111|22.287|24.754|23.633|22.752|
|DAVIS OneShot|24.125|23.088|22.260|24.726|23.607|22.702|
|UVG Rx|26.417|26.151|25.139|26.837|26.542|25.636|
|UVG Soft|24.251|24.096|23.279|25.340|25.126|24.302|
|UVG OneShot|24.216|24.046|23.221|25.287|25.059|24.240|

**适配不是修复。** 三者从各自 SHA 校验过的冻结权重开始，DAVIS-train 60 段，batch 1 × 连续 8 帧，256² 同裁剪和翻转，奇数步 GE20/8、偶数步 Clean，均 Rayleigh 10 dB；1000 步 AdamW，全帧 MSE，BF16，峰值 2e−5、40 步预热与余弦、权重衰减 .01、梯度裁剪 1，末步评测。每步输入、衰落、噪声和掩码的联合 SHA 在三组一致。发送端只调用 emit(video)，实际信道在此后施加。适配 GE20/8 的 OneShot 相对 Rx 仍为 −0.976 [−1.132,−0.835] / −1.396 [−1.965,−0.947] dB，0/30、0/7 胜；相对 Soft 为 −0.049 [−0.100,−0.005] / −0.063 [−0.178,+0.083]。这不是对其他衰落相干时间、FEC 保护或更长微调的否定。

[训练日志](training.csv) · [冻结及仅修控制](frozen.csv) · [适配](adapted.csv) · [配对区间](paired.csv) · [误码分层](control.csv) · [冻结逐帧](ber_frozen.csv) · [适配逐帧](ber_adapted.csv)

## 15C｜终稿图表与证据索引

[第 11–15 轮主表](master.csv) 的 source 列指向 reports/ 下原表，空白表示该协议未测或不适用。第 14 轮 ideal-3K 和本轮 LDPC、冻结与适配、三种子与单种子必须分层引用。[来源与检查点 SHA256](sources.csv) · [最终架构对照](../13/summary.csv) · [配对统计](../13/paired.csv) · [高清、LPIPS、外部参照](../14/summary.csv) · [计算与时延](../14/profile.csv)。

|图（PDF / 300 dpi PNG）|数据与读法|
|---|---|
|[预算](paper_figs/fig_tradeoff_davis.pdf) / [PNG](paper_figs/fig_tradeoff_davis.png)|[六档](tradeoff.csv)、[新增 P5 回放](tail.csv)、[顺序干预](../11/tax.csv)。实线 Reset、虚线 LF 共用 Soft16 零点，不能视为只改变码率的单一架构。|
|[交互](paper_figs/fig_factorial_2x2.pdf) / [PNG](paper_figs/fig_factorial_2x2.png)|[四格均值](cells.csv)、[交互区间](../13/factorial.csv)。虚线为无交互加和，Full − Struct − Decay + Off = +0.317 [0.206,0.445] dB·帧。|
|[时长](paper_figs/fig_duration_law.pdf) / [PNG](paper_figs/fig_duration_law.png)|[六点及区间](duration.csv)、[逐视频](../14/duration_video.csv)。首帧收益与名义时长 r=0.9839，与门均值 r=0.9657；后者按未取整数据复算。|
|[跨信道](paper_figs/fig_snr_cliff.pdf) / [PNG](paper_figs/fig_snr_cliff.png)|[同种子信道表](channels.csv)。左中为 AWGN，右为单点块衰落空心冻结和实心适配。|
|[恢复细节](paper_figs/fig_visual_recovery.pdf) / [PNG](paper_figs/fig_visual_recovery.png)|[整帧分数](visual.csv)、[裁剪位置](regions.csv)。第一个配对种子，红框按源 +1 到 +4 RGB 变化量最大的 144² 窗口选取（步幅 16），不按模型差筛图。照片为真实栅格，文字、框和曲线为矢量。|

**补测发现。** 原始第 10/11 轮表没有底部 5% 指标，本轮复原六个检查点并验证擦除掩码，GE20/8 共 540 条轨迹。每轨迹取成功接收帧最差 ceil(0.05N) 帧的 PSNR 均值，再平均种子与视频。以下不是第 13 轮等容量对照，不能替代最终模型的因果证据。

|历史模型|名义锚点 %|Clean 税 dB|Probe8 +1 dB|GE20/8 P5 dB|
|---|---:|---:|---:|---:|
|Soft16|0|0|21.206|22.758|
|Reset1|1.04|0.092|22.056|23.336|
|Reset2|2.08|0.172|22.280|23.467|
|LF4|4.17|0.418|22.285|23.405|
|LF8|8.33|0.673|22.508|23.411|
|LF12|12.50|0.912|22.633|23.381|

LF4 到 LF12 的首帧仍提高 0.348 dB，尾均值却略降；两项不可互相替代。第 13 轮最终模型在 DAVIS GE20/8 相比 Soft-Synth 全帧 −0.013 dB、P5 +0.484 dB；UVG 540p 同帧数短断链的 P5 反向。时长图以 120 fps 和连续帧为前提，最近异号点是 133 与 200 ms；局部插值 141.8 ms、六点线性拟合 157.3 ms，阴影表示两种估计之间，**不是阈值置信区间**。相关性基于六个聚合点，不是独立视频检验。长探针各自区间仍跨零。

![Visual recovery examples](paper_figs/fig_visual_recovery.png)

shooting 首帧 OneShot 21.61 vs Soft 19.53 dB，但仍落后 Rx，+4 已略低于 Soft；bike-packing 的 +2、+4 也没有持续优势。论文应把协同限定在指定权重、同门图和探针下，把物理时长视作工作条件而非普适阈值。

## 复现与封存

Windows / RTX 5060 Ti 16 GB，Python 3.11、PyTorch 2.x、PyAV 16.1.0，沿用第 14 轮环境。需要本地历史权重、DAVIS 清单与 UVG96；UVG_ROOT 指向本地 UVG96 根目录。仓库不含原视频、权重、矩阵头文件或中间缓存。重新编码需使用干净的 outputs/round15 缓存；下载矩阵由程序校验 SHA256。只重画前四张统计图无需 GPU；视觉图另需本地回放缓存。

```powershell
$env:PYTHONPATH='outputs/r14deps'
New-Item -ItemType Directory -Force outputs/round15
curl.exe -fsSL https://raw.githubusercontent.com/tavildar/LDPC/master/LdpcC/WiFiLDPC.h -o outputs/round15/WiFiLDPC.h
python -m experiments.ray_round15 $env:UVG_ROOT
python -m experiments.separation_round15 $env:UVG_ROOT
python -m experiments.replay_round15 visual
python -m experiments.replay_round15
python -m experiments.tables_round15
python -m experiments.paper_round15
python -m experiments.tables_round15
python -m unittest discover -s tests
```

本机 45/45 测试通过，含新增 CRC 与封装上限、校验子和单扰动回环、参考链阻断、仅控制干预。重建、训练和实码的端到端运行另用 CSV 审计，不以单测替代。`anchorjscc/` 相对第 14 轮无修改。
