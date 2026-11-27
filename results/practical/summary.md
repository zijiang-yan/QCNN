## E1: RL vs differentiable training (test sum rate / WMMSE)

| Method | K=8 | K=20 |
|---|---|---|
| CNN, differentiable rate loss (paper) | 0.9140 ± 0.0024 | 0.9047 ± 0.0011 |
| QNN, differentiable (paper) | 0.9148 ± 0.0007 | 0.9064 ± 0.0027 |
| QCNN, differentiable (paper) | 0.9137 ± 0.0015 | 0.9259 ± 0.0013 |
| CNN, REINFORCE | 0.8672 ± 0.0010 | 0.8848 ± 0.0029 |
| QNN, REINFORCE | 0.8682 ± 0.0002 | 0.8635 ± 0.0001 |
| CNN, DDPG | 0.8687 ± 0.0002 | 0.8642 ± 0.0000 |
| CNN, DDPG (softmax actor) | 0.8545 ± 0.0017 | 0.8057 ± 0.0128 |

Epochs to reach 0.90 (val, mean curve): CNN, differentiable rate loss (paper): K8=10, K20=34; QNN, differentiable (paper): K8=12, K20=59; QCNN, differentiable (paper): K8=6, K20=5; CNN, REINFORCE: K8=None, K20=None; QNN, REINFORCE: K8=None, K20=None; CNN, DDPG: K8=None, K20=None; CNN, DDPG (softmax actor): K8=None, K20=None

## E2: data efficiency (12,000 steps; test ratio | train-test gap)


**K = 8**

| Method | N=100 | N=500 | N=2000 | N=8000 (main runs) |
|---|---|---|---|---|
| Classical CNN | 0.7515 ± 0.0039 (gap +0.246) | 0.8690 ± 0.0029 (gap +0.116) | 0.8905 ± 0.0025 (gap +0.065) | 0.9140 ± 0.0024 |
| QNN | 0.8652 ± 0.0087 (gap +0.121) | 0.8792 ± 0.0051 (gap +0.085) | 0.8983 ± 0.0071 (gap +0.039) | 0.9148 ± 0.0007 |
| QNN, circuit removed | 0.8619 ± 0.0029 (gap +0.132) | 0.8767 ± 0.0068 (gap +0.096) | 0.9011 ± 0.0018 (gap +0.037) | 0.9137 ± 0.0032 |
| QCNN | 0.7856 ± 0.0194 (gap +0.211) | 0.8779 ± 0.0124 (gap +0.109) | 0.8980 ± 0.0157 (gap +0.063) | 0.9137 ± 0.0015 |
| QCNN, classical quadratic filter | 0.8071 ± 0.0070 (gap +0.191) | 0.8919 ± 0.0032 (gap +0.094) | 0.9090 ± 0.0054 (gap +0.045) | 0.9149 ± 0.0014 |

**K = 20**

| Method | N=100 | N=500 | N=2000 | N=8000 (main runs) |
|---|---|---|---|---|
| Classical CNN | 0.7599 ± 0.0026 (gap +0.242) | 0.8456 ± 0.0022 (gap +0.153) | 0.8807 ± 0.0013 (gap +0.097) | 0.9047 ± 0.0011 |
| QNN | 0.8745 ± 0.0010 (gap +0.099) | 0.8780 ± 0.0019 (gap +0.075) | 0.8925 ± 0.0028 (gap +0.038) | 0.9064 ± 0.0027 |
| QNN, circuit removed | 0.8746 ± 0.0032 (gap +0.106) | 0.8793 ± 0.0025 (gap +0.083) | 0.8923 ± 0.0031 (gap +0.041) | 0.9086 ± 0.0021 |
| QCNN | 0.7677 ± 0.0073 (gap +0.236) | 0.8604 ± 0.0192 (gap +0.140) | 0.9008 ± 0.0227 (gap +0.078) | 0.9259 ± 0.0013 |
| QCNN, classical quadratic filter | 0.7782 ± 0.0124 (gap +0.225) | 0.8768 ± 0.0026 (gap +0.119) | 0.9106 ± 0.0182 (gap +0.044) | 0.9140 ± 0.0127 |

## E3: shot budget (test ratio)


**K = 8**

| Model | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 1024 | exact |
|---|---|---|---|---|---|---|---|---|---|---|---|
| QNN | 0.9099 | 0.9123 | 0.9133 | 0.9139 | 0.9144 | 0.9147 | 0.9147 | 0.9148 | 0.9147 | 0.9148 | 0.9148 |
| QCNN | 0.8937 | 0.9050 | 0.9111 | 0.9120 | 0.9131 | 0.9138 | 0.9136 | 0.9140 | 0.9136 | 0.9135 | 0.9137 |

**K = 20**

| Model | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 1024 | exact |
|---|---|---|---|---|---|---|---|---|---|---|---|
| QNN | 0.9035 | 0.9050 | 0.9055 | 0.9063 | 0.9062 | 0.9064 | 0.9064 | 0.9064 | 0.9065 | 0.9064 | 0.9064 |
| QCNN | 0.8980 | 0.9159 | 0.9221 | 0.9246 | 0.9254 | 0.9254 | 0.9254 | 0.9258 | 0.9259 | 0.9259 | 0.9259 |

## E4: distribution shift (trained at 30 dBm, i.i.d.; ratio to WMMSE on the shifted set)


**K = 8**

| Method | nominal | P20 | P40 | corr07 |
|---|---|---|---|---|
| Classical CNN | 0.9140 ± 0.0024 | 0.8730 ± 0.0048 | 0.9355 ± 0.0048 | 0.9050 ± 0.0018 |
| QNN | 0.9148 ± 0.0007 | 0.8911 ± 0.0026 | 0.9592 ± 0.0029 | 0.8969 ± 0.0041 |
| QNN, circuit removed | 0.9137 ± 0.0032 | 0.8866 ± 0.0063 | 0.9566 ± 0.0024 | 0.8938 ± 0.0022 |
| QCNN | 0.9137 ± 0.0015 | 0.9039 ± 0.0006 | 0.9530 ± 0.0033 | 0.9006 ± 0.0004 |
| QCNN, classical quadratic filter | 0.9149 ± 0.0014 | 0.9047 ± 0.0026 | 0.9496 ± 0.0008 | 0.9018 ± 0.0017 |
| Equal-power RZF | 0.8687 | 0.8822 | 0.9106 | 0.8578 |

**K = 20**

| Method | nominal | P20 | P40 | corr07 |
|---|---|---|---|---|
| Classical CNN | 0.9047 ± 0.0011 | 0.8782 ± 0.0018 | 0.9361 ± 0.0007 | 0.8828 ± 0.0017 |
| QNN | 0.9064 ± 0.0027 | 0.8849 ± 0.0050 | 0.9496 ± 0.0057 | 0.8863 ± 0.0013 |
| QNN, circuit removed | 0.9086 ± 0.0021 | 0.8857 ± 0.0046 | 0.9487 ± 0.0092 | 0.8891 ± 0.0043 |
| QCNN | 0.9259 ± 0.0013 | 0.9141 ± 0.0011 | 0.9610 ± 0.0019 | 0.9136 ± 0.0014 |
| QCNN, classical quadratic filter | 0.9140 ± 0.0127 | 0.8946 ± 0.0158 | 0.9574 ± 0.0076 | 0.9000 ± 0.0128 |
| Equal-power RZF | 0.8642 | 0.8936 | 0.8627 | 0.8602 |

## E5: WMMSE iterations and CPU latency (1 thread)


**K = 8**: WMMSE (RZF init) ratio after T iters: T=0: 0.8687, T=1: 0.8962, T=2: 0.9131, T=3: 0.9245, T=5: 0.9389, T=10: 0.9563, T=20: 0.9692, T=50: 0.9815, T=100: 0.9877, T=300: 0.9930
- WMMSE iter: 1.605 ms (batch 1), 13.9 us/channel (batch 1000)
- RZF: 0.233 ms; reconstruction only: 0.164 ms
- Classical CNN: net 0.049 ms, net+recon 0.286 ms (batch 1); 4.7 us/channel (batch 1000)
- QNN: net 0.220 ms, net+recon 0.512 ms (batch 1); 5.1 us/channel (batch 1000)
- QNN, circuit removed: net 0.058 ms, net+recon 0.303 ms (batch 1); 4.8 us/channel (batch 1000)
- QCNN: net 0.145 ms, net+recon 0.422 ms (batch 1); 5.4 us/channel (batch 1000)
- QCNN, classical quadratic filter: net 0.221 ms, net+recon 0.453 ms (batch 1); 5.5 us/channel (batch 1000)

**K = 20**: WMMSE (RZF init) ratio after T iters: T=0: 0.8642, T=1: 0.8990, T=2: 0.9219, T=3: 0.9366, T=5: 0.9520, T=10: 0.9666, T=20: 0.9771, T=50: 0.9875, T=100: 0.9926, T=300: 0.9972
- WMMSE iter: 1.867 ms (batch 1), 63.5 us/channel (batch 1000)
- RZF: 0.295 ms; reconstruction only: 0.186 ms
- Classical CNN: net 0.066 ms, net+recon 0.336 ms (batch 1); 24.0 us/channel (batch 1000)
- QNN: net 0.232 ms, net+recon 0.592 ms (batch 1); 27.7 us/channel (batch 1000)
- QNN, circuit removed: net 0.078 ms, net+recon 0.352 ms (batch 1); 27.2 us/channel (batch 1000)
- QCNN: net 0.172 ms, net+recon 0.468 ms (batch 1); 26.0 us/channel (batch 1000)
- QCNN, classical quadratic filter: net 0.228 ms, net+recon 0.498 ms (batch 1); 28.4 us/channel (batch 1000)
