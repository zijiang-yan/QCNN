"""Aggregates results/practical/*.json -> results/practical/summary.md and slides/data/part2/*.dat (pgfplots)."""
import glob, json, os
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "results", "practical")
DAT = os.path.join(HERE, "slides", "data", "part2")
os.makedirs(DAT, exist_ok=True)
ARCHS = ["classical", "qnn", "qnn_nocircuit", "qcnn", "qcnn_quadfilter"]
LBL = dict(classical="Classical CNN", qnn="QNN", qnn_nocircuit="QNN, circuit removed", qcnn="QCNN",
           qcnn_quadfilter="QCNN, classical quadratic filter")
ref = {K: torch.load(os.path.join(HERE, "data", f"K{K}.pt"))["wmmse"].mean().item() for K in (8, 20)}
md = []


def ms(v):
    v = np.asarray(v, float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def fmt(v):
    m, s = ms(v)
    return f"{m:.4f} ± {s:.4f}"


def J(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, pattern)))]


# ---------------------------------------------------------------- E1 RL
md.append("## E1: RL vs differentiable training (test sum rate / WMMSE)\n")
md.append("| Method | K=8 | K=20 |\n|---|---|---|")
rows = {}
for K in (8, 20):
    curves = {}
    for key, pat, sign in [("grad_cnn", f"results/classical_K{K}_s?.json", -1),
                           ("grad_qnn", f"results/qnn_K{K}_s?.json", -1),
                           ("grad_qcnn", f"results/qcnn_K{K}_s?.json", -1),
                           ("rf_cnn", f"results/practical/rl_reinforce_classical_K{K}_s?.json", 1),
                           ("rf_qnn", f"results/practical/rl_reinforce_qnn_K{K}_s?.json", 1),
                           ("ddpg_cnn", f"results/practical/rl_ddpg_classical_K{K}_s?.json", 1),
                           ("ddpgsm_cnn", f"results/practical/rl_ddpgsm_classical_K{K}_s?.json", 1)]:
        js = J(pat)
        if not js:
            continue
        c = np.array([[sign * v * K / ref[K] for v in j["hist"]["val"]] for j in js])
        curves[key] = c.mean(0)
        rows.setdefault(key, {})[K] = [j["ratio"] for j in js]
    E = len(next(iter(curves.values())))
    with open(os.path.join(DAT, f"rl_curves_K{K}.dat"), "w") as f:
        f.write("epoch " + " ".join(curves) + "\n")
        for e in range(E):
            f.write(f"{e + 1} " + " ".join(f"{curves[k][e]:.5f}" for k in curves) + "\n")
    # epochs to reach 0.90
    for k, c in curves.items():
        hit = np.argmax(c >= 0.90) + 1 if (c >= 0.90).any() else None
        rows[k].setdefault("ep90", {})[K] = hit
names = dict(grad_cnn="CNN, differentiable rate loss (paper)", grad_qnn="QNN, differentiable (paper)",
             grad_qcnn="QCNN, differentiable (paper)", rf_cnn="CNN, REINFORCE", rf_qnn="QNN, REINFORCE",
             ddpg_cnn="CNN, DDPG", ddpgsm_cnn="CNN, DDPG (softmax actor)")
for k, v in rows.items():
    md.append(f"| {names[k]} | {fmt(v[8]) if 8 in v else '-'} | {fmt(v[20]) if 20 in v else '-'} |")
md.append("\nEpochs to reach 0.90 (val, mean curve): " +
          "; ".join(f"{names[k]}: K8={v['ep90'].get(8)}, K20={v['ep90'].get(20)}" for k, v in rows.items()))

# ---------------------------------------------------------------- E2 data efficiency
md.append("\n## E2: data efficiency (12,000 steps; test ratio | train-test gap)\n")
for K in (8, 20):
    md.append(f"\n**K = {K}**\n\n| Method | N=100 | N=500 | N=2000 | N=8000 (main runs) |\n|---|---|---|---|---|")
    with open(os.path.join(DAT, f"data_eff_K{K}.dat"), "w") as f:
        f.write("N " + " ".join(f"{a} {a}_sd" for a in ARCHS) + "\n")
        table = {}
        for N in (100, 500, 2000, 8000):
            vals = []
            for a in ARCHS:
                if N == 8000:
                    js = J(f"results/{a}_K{K}_s?.json")
                    r, gap = [j["ratio"] for j in js], None
                else:
                    js = J(f"results/practical/data_{a}_K{K}_N{N}_s?.json")
                    r = [j["ratio"] for j in js]
                    gap = [j["train_ratio"] - j["ratio"] for j in js]
                table.setdefault(a, []).append((r, gap))
                m, s = ms(r)
                vals.append(f"{m:.5f} {s:.5f}")
            f.write(f"{N} " + " ".join(vals) + "\n")
    for a in ARCHS:
        cells = []
        for r, gap in table[a]:
            cells.append(fmt(r) + ("" if gap is None else f" (gap {np.mean(gap):+.3f})"))
        md.append(f"| {LBL[a]} | " + " | ".join(cells) + " |")

# ---------------------------------------------------------------- E3/E4 evaluations
ev = json.load(open(os.path.join(P, "eval.json")))
md.append("\n## E3: shot budget (test ratio)\n")
SH = ["1", "2", "4", "8", "16", "32", "64", "128", "256", "1024", "exact"]
for K in (8, 20):
    sh = [e for e in ev if e["task"][0] == "shots" and e["task"][1] == K]
    md.append(f"\n**K = {K}**\n\n| Model | " + " | ".join(SH) + " |\n|---|" + "---|" * len(SH))
    with open(os.path.join(DAT, f"shots_K{K}.dat"), "w") as f:
        f.write("S qnn qnn_sd qcnn qcnn_sd\n")
        for S in SH[:-1]:
            f.write(S + " " + " ".join("%.5f %.5f" % ms([e[a][S] for e in sh]) for a in ("qnn", "qcnn")) + "\n")
    for a in ("qnn", "qcnn"):
        md.append(f"| {a.upper()} | " + " | ".join(f"{np.mean([e[a][S] for e in sh]):.4f}" for S in SH) + " |")

md.append("\n## E4: distribution shift (trained at 30 dBm, i.i.d.; ratio to WMMSE on the shifted set)\n")
C = ["nominal", "P20", "P40", "corr07"]
for K in (8, 20):
    sf = [e for e in ev if e["task"][0] == "shift" and e["task"][1] == K]
    md.append(f"\n**K = {K}**\n\n| Method | " + " | ".join(C) + " |\n|---|---|---|---|---|")
    for a in ARCHS:
        md.append(f"| {LBL[a]} | " + " | ".join(fmt([e[a][c] for e in sf]) for c in C) + " |")
    md.append("| Equal-power RZF | " + " | ".join(f"{sf[0]['eq_rzf'][c]:.4f}" for c in C) + " |")

# ---------------------------------------------------------------- E5 latency
lat = json.load(open(os.path.join(P, "latency.json")))
md.append("\n## E5: WMMSE iterations and CPU latency (1 thread)\n")
with open(os.path.join(DAT, "wmmse_trace.dat"), "w") as f:
    f.write("T K8 K20\n")
    for T in range(0, 31):
        f.write(f"{T} {lat['8']['wmmse_trace'][T]:.5f} {lat['20']['wmmse_trace'][T]:.5f}\n")
for K in ("8", "20"):
    L = lat[K]
    tr = L["wmmse_trace"]
    md.append(f"\n**K = {K}**: WMMSE (RZF init) ratio after T iters: " +
              ", ".join(f"T={T}: {tr[T]:.4f}" for T in (0, 1, 2, 3, 5, 10, 20, 50, 100, 300)))
    md.append(f"- WMMSE iter: {L['wmmse_iter_ms']:.3f} ms (batch 1), "
              f"{L['wmmse_batch1000_per_iter_per_ch_us']:.1f} us/channel (batch 1000)")
    md.append(f"- RZF: {L['rzf_ms']:.3f} ms; reconstruction only: {L['recon_ms']:.3f} ms")
    for a in ARCHS:
        md.append(f"- {LBL[a]}: net {L[a + '_net_ms']:.3f} ms, net+recon {L[a + '_total_ms']:.3f} ms (batch 1); "
                  f"{L[a + '_batch1000_per_ch_us']:.1f} us/channel (batch 1000)")

open(os.path.join(P, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
