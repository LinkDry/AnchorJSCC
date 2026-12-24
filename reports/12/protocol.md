# Round 12 | locked before training

Primary Shared: 1/96 current-only learned projection, shared with ordinary latent synthesis and disagreement sensing. Sensor: same budget but no ordinary anchor input. Off: disable only Shared recovery. Matched Soft20: replay Round 11's Soft16 +400 training schedule, data, traces and parent; additional projection parameters use a separate learning rate. No brightness replacement in the reset. No model selection on either evaluation set.

DAVIS: reuse Round 10/11 paired Rx-Multiscale, Soft16, Soft20, Reset1. All 1999 frames, 30 videos, seeds 605..607 + 1000 index; same AWGN, GE and aligned probes. Target <=0.05 dB mean clean cost vs Soft16, positive lower 95% bound vs Rx, positive first-four sum vs Soft16 for both probes and bike-packing, all four GE positive vs both Soft controls; distinguish significant vs nominal.

UVG: frozen primary and four references (Framewise-Freeze, Rx, Soft16, Soft20), alphabetic order, RGB96 ffmpeg, area 960x540, all seven sequences, same paired seeds, clean, probes and GE20 lengths 4 and 8. Exploratory only. Both datasets: equal video weights after seed averaging, paired 10000-draw video bootstrap seed 50. No joint significance claim.
