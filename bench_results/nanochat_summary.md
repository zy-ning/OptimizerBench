## nanochat pretrain — all runs

| Optim | Dataset | LR | val_bpb (eval) | val_bpb (train-end) | CORE (eval) | Status |
|---|---|---|---|---|---|---|
| baseline | climbmix | 0.010 | 0.7692 | 0.7695 | 0.2009 | ok |
| baseline | climbmix | 0.020 | 0.7668 | 0.7672 | 0.1993 | ok |
| baseline | climbmix | 0.040 | 0.7727 | 0.7730 | 0.2090 | ok |
| baseline | dclm | 0.020 | 0.9671 | 0.9682 | 0.1836 | ok |
| mousse | climbmix | 0.005 | 0.7600 | 0.7603 | 0.2266 | ok |
| mousse | climbmix | 0.010 | 0.7528 | 0.7531 | 0.2321 | ok |
| mousse | climbmix | 0.020 | 0.7535 | 0.7538 | 0.2203 | ok |
| mousse | dclm | 0.010 | 0.9559 | 0.9570 | 0.1857 | ok |
| muonsphere_lite | climbmix | 0.003 | 0.7673 | 0.7677 | 0.2097 | ok |
| muonsphere_lite | climbmix | 0.005 | 0.7686 | 0.7689 | 0.2070 | ok |
| muonsphere_lite | climbmix | 0.010 | 0.8061 | 0.8066 | 0.1826 | ok |
| muonsphere_lite | dclm | 0.003 | 0.9849 | 0.9859 | 0.1807 | ok |
| polar_express | climbmix | 0.010 | nan | nan | — | **NaN** |
| polar_express | climbmix | 0.020 | nan | nan | — | **NaN** |
| polar_express | climbmix | 0.040 | nan | nan | 0.1458 | **NaN** |
| rmnp | climbmix | 0.003 | 1.5356 | 1.5362 | — | ok |
| rmnp | climbmix | 0.005 | 1.4896 | 1.4901 | — | ok |
| rmnp | climbmix | 0.010 | 1.3169 | 1.3174 | 0.0017 | ok |
| sso_full | climbmix | 0.003 | — | — | — | incomplete |
| sso_full | climbmix | 0.005 | — | — | — | incomplete |
| sso_full | climbmix | 0.010 | — | — | — | incomplete |

## nanochat pretrain — best (non-NaN) LR per (optim, dataset)

| Optim | Dataset | Best LR | val_bpb (eval) | CORE | num_iters |
|---|---|---|---|---|---|
| baseline | climbmix | 0.020 | 0.7668 | 0.1993 | 4357 |
| baseline | dclm | 0.020 | 0.9671 | 0.1836 | 4357 |
| mousse | climbmix | 0.010 | 0.7528 | 0.2321 | 4357 |
| mousse | dclm | 0.010 | 0.9559 | 0.1857 | 4357 |
| muonsphere_lite | climbmix | 0.003 | 0.7673 | 0.2097 | 4357 |
| muonsphere_lite | dclm | 0.003 | 0.9849 | 0.1807 | 4357 |
| polar_express | climbmix | 0.010 | nan | — | 4357 |
| rmnp | climbmix | 0.010 | 1.3169 | 0.0017 | 4357 |
| sso_full | climbmix | 0.003 | — | — | None |
