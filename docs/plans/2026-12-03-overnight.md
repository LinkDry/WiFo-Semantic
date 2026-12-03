# Overnight PHY Diagnostics Implementation Plan

Approved: run four stages locally with no download, upstream edits, commits or push. Do not pad runtime to fill the estimated overnight window.

1. Confirm Table 1 and actual MAT axes (v7.3 D1/D5, v5 D17), separate `[B,T,F,R,A]` link convention from published `[B,T,A,F]` model input. Validate MRT, RX-pilot LMMSE, and known complex phase offsets with tests.
2. Run public D1/D5/D17 under 10/15/20 dB pilot SNR, native preprocessing, causal MRT, and trajectory-disjoint dev/calibration/test. Report trajectory-paired intervals and per-trajectory reference NMSE in addition to link metrics.
3. Compare original geometry/axis, corrected axes only, unit-complex-power normalization, D1/D5 grid and transmitter configuration; run stationary/transition and 10/15/20 dB paired pilots. Isolate phase measurements and predicted SVD versus noisy RX-pilot LMMSE versus fixed beam basis and quality-only selection.
4. Select WiFo-win conditions on dev only, fit one-sided quantiles per horizon and tone on calibration, test fixed-size high-priority sets on untouched trajectories. Generate Chinese report, numerical CSVs and plots; verify stage order, counts and memory.
