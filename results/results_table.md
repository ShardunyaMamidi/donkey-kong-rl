| Variant | Seeds | Final score (mean ± SD) | Median [IQR] of episodes | Best eval | AUC | vs. random | p (MWU) | p (Welch) | Steps/s | Time (min) | Params |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Random | 3 | 158 ± 14 | 100 [100–200] | 240 | 138 | – | <0.001 | 0.068 | 2217 | 2 | 0 |
| DQN | 3 | 58 ± 51 | 0 [0–100] | 167 | 36 | -63% | – | – | 72 | 48 | 1.69M |
| Double DQN | 3 | 53 ± 29 | 0 [0–100] | 207 | 64 | -66% | 0.562 | 0.903 | 66 | 53 | 1.69M |
| Dueling DQN | 3 | 47 ± 31 | 0 [0–100] | 253 | 46 | -70% | 0.275 | 0.765 | 55 | 63 | 3.30M |
| PER DQN | 3 | 67 ± 13 | 0 [0–100] | 167 | 54 | -58% | 0.928 | 0.794 | 75 | 46 | 1.69M |
| Double+Dueling+PER | 3 | 76 ± 37 | 100 [0–100] | 207 | 68 | -52% | 0.166 | 0.652 | 50 | 69 | 3.30M |
| PPO | 3 | 160 ± 20 | 100 [100–200] | 227 | 131 | +1% | <0.001 | 0.059 | 196 | 19 | 1.69M |

Final score: per-seed mean of the last 3 evaluation rounds (each 5 episodes), then mean ± SD across seeds. Median [IQR]: pooled final evaluation episodes. AUC: time-averaged evaluation score over training. p (MWU): two-sided Mann-Whitney U on pooled final evaluation episodes vs DQN. p (Welch): Welch's t-test on per-seed final scores vs DQN (very low power with 3 seeds).
