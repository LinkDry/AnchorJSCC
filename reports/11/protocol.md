# Round 11 | fixed before scoring

Use Round 10's full validation cohort, seed schedule, noise, masks and macro estimator. Reuse unchanged Rx-Multiscale, Soft16 and LF4 measurements. No validation-based selection. Single deterministic budget per model including cold start. No PAN or feedback.

11A: ordered clean interventions at Soft16 weights: nested deletions, LF4 layout, oracle matched additive base, oracle noiseless anchor with receiver's own predictor, noisy current anchor given preceding noiseless-anchor rollout, real recurrent noisy anchor. Then switch to LF4 weights. Oracle outputs are offline diagnostics only. Differences are order-dependent, not independent causal effects. Check additional adaptation with +400 paired steps from LF4 and Soft16, not an asymptotic estimate.

11B/C: primary 1/96, secondary 1/48 of K for current-only structure; +400 steps from Soft16 with identical schedule to continuation controls. Evaluate primary without reset at identical weights. No switching winners. Require clean cost <=0.10 dB vs Soft16, positive lower paired CI vs Rx on clean, Probe8 +1 gain >=2.5 dB vs Soft16; check +1..4 cumulative and all GE totals against both and matched continuation. Distinguish point gains from lower bounds above zero. Report paired video bootstrap 95% (10000 draws, seed 50), no multiple-testing adjustment.
