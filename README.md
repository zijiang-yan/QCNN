# Reproduction: arXiv:2408.04747 — Hybrid Quantum-Classical NNs for Downlink Beamforming

Zhang, Zheng, Koike-Akino, Wong, Burton (2024). Paper: [arXiv:2408.04747](https://arxiv.org/abs/2408.04747).

An independent PyTorch reproduction of the paper's classical CNN, hybrid QNN (HQNN, with transfer-learning variant) and quanvolutional QCNN for unsupervised sum-rate beamforming, plus classical ablations that test what the quantum layers contribute.

## Repository layout

| File | Contents |
|---|---|
| `hqnn.py` | Channel model, beamformer reconstruction, sum rate, WMMSE baseline; batched exact statevector / density-matrix simulator of the paper's PQC (angle or amplitude embedding, CNOT + R_y layers, bit-flip / depolarizing noise, finite shots); all networks: `ClassicalNN`, `HybridQNN`, `HybridQCNN`, and the ablations |
| `run_experiments.py` | Data generation, all training jobs (resumable, multiprocess), post-hoc CSI / noise / shot evaluations |
| `report.py` | Builds `results/tables.md` and `figs/` |
| `practical_experiments.py`, `report_practical.py` | Follow-up experiments: RL vs. differentiable training, data efficiency, shot budget, distribution shift, latency → `results/practical/` |
| `results/` | Saved per-run JSON results and summary tables |
| `figs/` | Generated figures |

Install: `pip install -r requirements.txt` (CPU PyTorch is enough; no quantum SDK is needed).

## 1. The idea in one page

**Problem.** MISO downlink with a BS having Nt antennas and K single-antenna users, under a total power constraint P. Maximise the sum rate Σ log2(1+SINR_k). WMMSE (iterative) is the reference and upper bound.

**Trick that makes learning easy (inherited from Xia et al. 2020; it is not quantum).** The optimal beamformer has a known structure,

  w_k = √p_k · (I + Σ_j q_j h_j h_jᴴ/σ²)⁻¹ h_k / ‖·‖.

So the network predicts only 2K powers (p, q) instead of 2·Nt·K beamformer entries. Training is unsupervised: loss = −sum rate, computed through the closed-form beamformer.

**Classical baseline.** Input K×2Nt×1 (users as CNN channels) → Conv(K→F=8, 3×3) → ReLU → BN → Flatten → FC(2K) → Sigmoid.

**Hybrid 1: "QNN".** Replace the big FC with FC1(→Q=4, tanh) → PQC → FC2(→2K).
- The PQC uses the Mari et al. "dressed quantum circuit": H + Ry(c_i) angle embedding, then L × [CNOT chain + Ry(θ)], then ⟨Z_i⟩.
- Parameters grow like O(K + Nt) instead of O(K·Nt).
- *Transfer* variant: freeze the CNN pretrained in the classical NN and train only FC1, PQC and FC2.

**Hybrid 2: "QCNN" (quanvolution).** Each non-overlapping 2×2 patch of the K×2Nt input is amplitude-encoded into 2 qubits. A shared trainable 2-qubit PQC then gives 2 output channels. The result is a K/2 × Nt × 2 tensor that feeds the classical CNN + FC.

**Claims.**
1. QNN gives the same sum rate as the classical NN with far fewer parameters.
2. QCNN gives a higher sum rate, especially for large K.
3. Both are robust to small NISQ noise.

## 2. What was reproduced, and how

Everything is in PyTorch. `hqnn.py` contains the channel model, beamformer, WMMSE, a batched exact simulator for the circuits, and all networks. The runner is `run_experiments.py` and `report.py` builds the tables and figures.

**Simulator.**
- All gates (H, Ry, CNOT) are real, so the statevector stays a real 2^Q vector.
- Exact autograd gradients are equivalent to parameter-shift on a noiseless device.
- Validated against brute-force matrix simulation (error ~1e-7).
- Noise runs use a density-matrix simulation. Finite-shot evaluation is also included.

**Setup (as in the paper).**
- Path loss 128.1+37.6·log10(d km), users at 100–500 m, Rayleigh fading, 20 MHz bandwidth, −174 dBm/Hz, P = 30 dBm, K = Nt.
- 10k training samples (20% used for validation), 1k test samples, 150 epochs, batch 100, Adam with lr 1e-3.
- θ initialised uniformly in [−2π, 2π]. Q=4, L=2 for the QNN; Q=2 for the QCNN.
- **3 seeds per configuration.** The paper appears to report single runs.

**Assumptions where the paper is silent.**
- QNN angle = tanh(·)·π/2, as in the Mari et al. reference implementation.
- QCNN columns are laid out [Re | Im], so a 2×2 patch covers 2 users × 2 antennas.
- WMMSE runs 1000 iterations from the better of the MRT and RZF initialisations.
- Noise channel is applied on every qubit after the embedding and after every layer, at test time only (as in the paper).

**Not reproduced.** The IBM FakeLima/FakeVigo/FakeCasablanca emulator table, which needs Qiskit and calibration data.

**Extra baselines and ablations (not in the paper).**
- *Equal-power RZF*: p = q = 1/K, no learning.
- *QNN, circuit removed*: FC1 → tanh → FC2, i.e. the same 4-wide bottleneck without the PQC.
- *QCNN, classical filter*: per-patch normalisation → Linear(4→2) → tanh.
- *QCNN, classical quadratic filter*: x̂ᵀA_i x̂ with free symmetric A_i. A 2-qubit amplitude-embedded real circuit computes exactly x̂ᵀ(UᵀZ_iU)x̂, so this is the same functional form with no circuit.

## 3. Results (sum rate / WMMSE; mean ± std over 3 seeds)

| Method | K=4 | K=6 | K=8 | K=10 | K=20 |
|---|---|---|---|---|---|
| Classical NN | 0.922 ± .001 | 0.915 ± .001 | 0.914 ± .002 | 0.911 ± .001 | 0.905 ± .001 |
| *paper* | *0.933* | *0.913* | *0.914* | *0.910* | *0.899* |
| QNN | 0.925 ± .006 | 0.919 ± .002 | 0.915 ± .001 | 0.916 ± .002 | 0.906 ± .003 |
| *paper* | *0.932* | *0.924* | *0.919* | *0.909* | *0.902* |
| QNN (transfer) | 0.925 ± .007 | 0.919 ± .004 | 0.912 ± .003 | 0.912 ± .003 | 0.896 ± .005 |
| *paper* | *0.935* | *0.911* | *0.911* | *0.915* | *0.909* |
| QCNN | 0.914 ± .005 | 0.913 ± .000 | 0.914 ± .002 | 0.920 ± .004 | **0.926 ± .001** |
| *paper* | *0.926* | *0.926* | *0.915* | *0.924* | *0.922* |
| QNN, circuit removed | 0.927 ± .003 | 0.920 ± .003 | 0.914 ± .003 | 0.916 ± .006 | 0.909 ± .002 |
| QCNN, classical linear filter | 0.910 ± .002 | 0.909 ± .004 | 0.908 ± .004 | 0.900 ± .013 | 0.895 ± .007 |
| QCNN, classical quadratic filter | 0.918 ± .001 | 0.918 ± .007 | 0.915 ± .001 | 0.923 ± .003 | 0.914 ± .013 |
| Equal-power RZF (no learning) | 0.908 | 0.880 | 0.869 | 0.869 | 0.864 |

![sum rate](figs/sumrate_vs_K.png)

Full tables are in [results/tables.md](results/tables.md). They cover the L/Q sweeps, embeddings, parameter counts, CSI error, noise and shots. Figures: [figs/losses.png](figs/losses.png), [figs/params.png](figs/params.png) and [figs/noise.png](figs/noise.png).

## 4. Findings

**Reproduces.**
- **Absolute numbers.** Most cells are within about ±0.01 of the paper. Our K=4 numbers are about 0.01 lower; at the paper's 3rd decimal place, single-seed differences are noise. Every method lands at about 0.90–0.93 of WMMSE.
- **QNN ≈ classical NN in sum rate, with fewer parameters.** At K=20 the counts are 2956 vs 14304 (21%), and 1492 (10%) for transfer, exactly matching Fig. 7. The model parameter counts equal the paper's formulas exactly.
- **QCNN improves with K.** It is the best method at K=20 (0.926 vs 0.905), and its training loss converges fastest, as in Fig. 6.
- **L and Q hardly matter.** Across L ∈ {2,3,4,6} and Q ∈ {2,4,6,8}, everything stays at 0.912–0.917.
- **Amplitude embedding hurts the QNN.** This matches the paper.
- **Noise.** Robust for p ≤ 0.05, degrading towards p = 0.5. At p = 0.5 the bit-flip channel makes ⟨Z⟩ = 0, so the QNN output is constant and the rate falls to the equal-power-RZF level (about 0.865 at K=8, matching the paper's 0.866). 1000-shot measurement has no measurable effect.

**What the ablations add (the "idea" behind the numbers).**
1. **The learning margin is small.** Equal-power RZF with no network already reaches 0.86–0.91 of WMMSE, because the model-based beamformer structure does most of the work. Every network, classical or quantum, adds about 2–6 percentage points on top.
2. **The QNN's advantage is a bottleneck, not a quantum effect.** Delete the circuit and keep FC1(→4) → tanh → FC2: the sum rate is the same or slightly better (0.909 vs 0.906 at K=20), with 8 fewer parameters. The O(K+Nt) parameter scaling comes entirely from the 4-dimensional bottleneck. The 4-qubit, real-valued PQC is exactly simulable: a fixed trigonometric feature map followed by a 16×16 orthogonal rotation.
3. **The QCNN gain is mostly the filter's functional form.**
   - A linear classical patch filter is clearly worse (0.895 at K=20).
   - A classical *quadratic* filter, which is mathematically the same family as the 2-qubit circuit, matches or beats the QCNN for K ≤ 10.
   - At K=20 it reaches 0.914 ± 0.013 against 0.926 ± 0.001: the circuit's constraint (an orthogonal U, eigenvalues ±1) seems to act as a useful regulariser there. This edge is a parameterisation effect, not a quantum resource.
4. **The QCNN parameter saving is marginal.** It uses 0.83–0.95× the classical parameters, increasing toward 1 with K. Its claimed asymptotic ratio Q/2^{Q/2} equals 1 for the Q=2 used, and any saving comes from the stride-2 down-sampling.
5. **The QCNN angle embedding does not reproduce.** The paper reports a large loss with angle embedding. In ours, angle embedding (4 qubits) is *better* for K ≤ 10 (0.923–0.927) and worse at K=20. The scaling is unspecified in the paper, so it is sensitive to details.

**Does not reproduce (spec ambiguity).**
- **Imperfect CSI.** With h = ĥ + Δh, Δh ~ CN(0, σe²) on the unit-variance fading, rates collapse (about 0.70 at σe² = 0.01, 0.29 at 0.2). The paper shows only a gentle decline (0.92 → 0.89). Its error must be scaled differently, and the scaling isn't specified. In both cases QNN ≈ classical; the paper's ~0.013 QNN edge doesn't appear, and we see none.
- **Noise sensitivity.** Ours degrades more slowly at p = 0.1–0.2 than the paper's. That depends on where the noise channels are placed, which the paper doesn't specify.

**Bottom line.** The paper's engineering results reproduce well. The paper reads them as a *quantum* advantage, but the ablations tie them to classical factors:
- the model-based power-vector output;
- a narrow bottleneck (for the QNN);
- a normalised quadratic patch feature (for the QCNN).

All of these are exactly simulable at this size. For new QML-for-wireless work, the fair baselines to include are these equivalent-architecture classical ablations, not just the paper's classical CNN.

## 5. Running it

```
python run_experiments.py prep            # data + WMMSE reference   (~4 min)
python run_experiments.py train -j 24     # 153 training jobs, resumable (~15 min on 28 cores)
python run_experiments.py post -j 24      # CSI / noise / shot evaluations
python report.py                          # results/tables.md + figs/

# follow-up "practical benefit" experiments (need the models from the steps above)
python practical_experiments.py prep
python practical_experiments.py train -j 14
python practical_experiments.py eval
python practical_experiments.py latency
python report_practical.py                # results/practical/summary.md
```
`data/` (generated channels, ~130 MB) and `models/` (checkpoints) are not tracked; the commands above regenerate them.
On Windows, 24 workers can exhaust the paging file at startup ("WinError 1455"). Pool workers are respawned automatically, but `-j 12` avoids it.
