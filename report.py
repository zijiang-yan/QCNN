"""Aggregates results/ into tables (printed as markdown -> results/tables.md) and figures (figs/)."""
import glob, json, os, sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hqnn import p_cnn, p_qnn, p_qnn_t, p_qcnn  # noqa
import torch

RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)
KS = [4, 6, 8, 10, 20]
COL = {"Classical NN": "#2a78d6", "QNN": "#eb6834", "QNN (transfer)": "#1baf7a", "QCNN": "#eda100",
       "QNN, circuit removed": "#52514e", "QCNN, classical filter": "#8a8984",
       "QCNN, classical quadratic filter": "#c98500", "Equal-power RZF": "#b9b8b2"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.8,
                     "legend.frameon": False})

R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(RES, "*.json"))
     if not f.endswith("post.json")}
POST = json.load(open(os.path.join(RES, "post.json"))) if os.path.exists(os.path.join(RES, "post.json")) else []
PAPER = {  # Table V of the paper (K = Nt)
    "Classical NN": [0.9330, 0.9134, 0.9135, 0.9103, 0.8988],
    "QNN": [0.9320, 0.9235, 0.9191, 0.9088, 0.9023],
    "QNN (transfer)": [0.9346, 0.9114, 0.9112, 0.9151, 0.9094],
    "QCNN": [0.9256, 0.9262, 0.9149, 0.9241, 0.9223],
}
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))


def get(name, key="ratio"):
    vals = [R[f"{name.format(s=s)}"][key] for s in range(3) if name.format(s=s) in R]
    return np.array(vals)


def ms(v, d=4):
    return "–" if len(v) == 0 else (f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}" if len(v) > 1 else f"{v[0]:.{d}f}")


METHODS = {
    "Classical NN": ("classical_K{K}_s{{s}}", "ratio"),
    "QNN": ("qnn_K{K}_s{{s}}", "ratio"),
    "QNN (transfer)": ("classical_K{K}_s{{s}}", "transfer_ratio"),
    "QCNN": ("qcnn_K{K}_s{{s}}", "ratio"),
    "QNN, circuit removed": ("qnn_nocircuit_K{K}_s{{s}}", "ratio"),
    "QCNN, classical filter": ("qcnn_classicalfilter_K{K}_s{{s}}", "ratio"),
    "QCNN, classical quadratic filter": ("qcnn_quadfilter_K{K}_s{{s}}", "ratio"),
}
eq = {K: (lambda d: (d["eq_rzf"].mean() / d["wmmse"].mean()).item())(torch.load(os.path.join(HERE, "data", f"K{K}.pt")))
      for K in KS}

# ---------------------------------------------------------------- Table V: rate vs K
P("## Sum rate vs K = Nt (fraction of WMMSE; ours = mean ± std over 3 seeds, paper = single number)\n")
P("| Method | " + " | ".join(f"K={K}" for K in KS) + " |")
P("|---|" + "---|" * len(KS))
table = {}
for m, (pat, key) in METHODS.items():
    table[m] = [get(pat.format(K=K), key) for K in KS]
    P(f"| {m} | " + " | ".join(ms(v) for v in table[m]) + " |")
    if m in PAPER:
        P(f"| *{m} (paper)* | " + " | ".join(f"*{x:.4f}*" for x in PAPER[m]) + " |")
P("| Equal-power RZF (no learning) | " + " | ".join(f"{eq[K]:.4f}" for K in KS) + " |")
P("")

fig, ax = plt.subplots(figsize=(7.2, 4.2))
x = np.arange(len(KS))
for i, m in enumerate(["Classical NN", "QNN", "QNN (transfer)", "QCNN"]):
    mu = np.array([v.mean() for v in table[m]]); sd = np.array([v.std(ddof=1) if len(v) > 1 else 0 for v in table[m]])
    ax.errorbar(x + (i - 1.5) * 0.08, mu, yerr=sd, color=COL[m], lw=2, marker="o", ms=6, capsize=3, label=f"{m} (ours)")
    ax.plot(x + (i - 1.5) * 0.08, PAPER[m], color=COL[m], lw=0, marker="x", ms=7, alpha=0.9)
for m, mk in [("QNN, circuit removed", "s"), ("QCNN, classical filter", "s"), ("QCNN, classical quadratic filter", "^")]:
    mu = np.array([v.mean() for v in table[m]])
    ax.plot(x, mu, color=COL[m], lw=1.5, ls="--", marker=mk, ms=5, label=m)
ax.plot(x, [eq[K] for K in KS], color=COL["Equal-power RZF"], lw=2, ls=":", label="Equal-power RZF (no NN)")
ax.plot([], [], color="#52514e", lw=0, marker="x", label="paper (Table V)")
ax.set_xticks(x, [str(K) for K in KS]); ax.set_xlabel("K = Nt"); ax.set_ylabel("Sum rate / WMMSE")
ax.set_title("Sum rate vs number of users", loc="left")
ax.legend(fontsize=8, ncol=2, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "sumrate_vs_K.png"), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- Tables III/IV: L and Q sweeps
P("## QNN hyper-parameters, K = Nt = 8\n")
L_paper = {2: 0.9202, 3: 0.9168, 4: 0.9232, 6: 0.9259}
Q_paper = {2: 0.9165, 4: 0.9202, 6: 0.9201, 8: 0.9168}
P("| L (Q=4) | ours | paper |\n|---|---|---|")
for L in [2, 3, 4, 6]:
    P(f"| {L} | {ms(get('qnn_K8_s{s}' + ('' if L == 2 else f'_L{L}')))} | {L_paper[L]} |")
P("\n| Q (L=2) | ours | paper |\n|---|---|---|")
for Q in [2, 4, 6, 8]:
    P(f"| {Q} | {ms(get('qnn_K8_s{s}' + ('' if Q == 4 else f'_Q{Q}')))} | {Q_paper[Q]} |")
P("")

# ---------------------------------------------------------------- Table VI: embeddings
P("## Embedding (fraction of WMMSE)\n")
P("| Method | " + " | ".join(f"K={K}" for K in KS) + " |\n|---|" + "---|" * len(KS))
for lab, pat, key in [("QNN, angle", "qnn_K{K}_s{{s}}", "ratio"), ("QNN, amplitude", "qnn_K{K}_s{{s}}_embedamplitude", "ratio"),
                      ("QNN transfer, angle", "classical_K{K}_s{{s}}", "transfer_ratio"),
                      ("QNN transfer, amplitude", "classical_K{K}_s{{s}}_embedamplitude", "transfer_ratio"),
                      ("QCNN, amplitude", "qcnn_K{K}_s{{s}}", "ratio"), ("QCNN, angle", "qcnn_K{K}_s{{s}}_embedangle", "ratio")]:
    P(f"| {lab} | " + " | ".join(ms(get(pat.format(K=K), key)) for K in KS) + " |")
P("")

# ---------------------------------------------------------------- Fig. 7: parameter counts
Kp = np.arange(4, 41, 2)
P("## Trainable parameters (measured from the PyTorch models = paper's formulas)\n")
P("| K=Nt | Classical | QNN | QNN transfer | QCNN | QNN/Classical | QCNN/Classical |\n|---|---|---|---|---|---|---|")
for K in KS:
    c = R[f"classical_K{K}_s0"]
    P(f"| {K} | {c['n_params']} | {R[f'qnn_K{K}_s0']['n_params']} | {c['transfer_n_params']} | "
      f"{R[f'qcnn_K{K}_s0']['n_params']} | {R[f'qnn_K{K}_s0']['n_params'] / c['n_params']:.3f} | "
      f"{R[f'qcnn_K{K}_s0']['n_params'] / c['n_params']:.3f} |")
P("")
fig, ax = plt.subplots(figsize=(6, 3.8))
for lab, f in [("QNN", p_qnn), ("QNN (transfer)", p_qnn_t), ("QCNN", p_qcnn)]:
    ax.plot(Kp, [f(K, K) / p_cnn(K, K) for K in Kp], color=COL[lab], lw=2, label=lab)
ax.axhline(1, color=COL["Classical NN"], lw=1.5, ls="--", label="Classical NN")
ax.set_xlabel("K = Nt"); ax.set_ylabel("Params / classical NN params"); ax.set_ylim(0, 1.15)
ax.set_title("Normalised trainable parameters (F=8, m=3, L=2)", loc="left"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "params.png"), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- Fig. 6: losses
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, s in zip(axs, [0, 1]):
    c = R[f"classical_K8_s{s}"]
    for lab, h in [("Classical NN", c["hist"]), ("QNN", R[f"qnn_K8_s{s}"]["hist"]),
                   ("QNN (transfer)", c["transfer_hist"]), ("QCNN", R[f"qcnn_K8_s{s}"]["hist"])]:
        ax.plot(np.arange(1, 151), h["train"], color=COL[lab], lw=2, label=f"{lab} train")
        ax.plot(np.arange(1, 151), h["val"], color=COL[lab], lw=1.2, ls="--")
    ax.set_title(f"K = Nt = 8, seed {s} (solid train, dashed val)", loc="left", fontsize=9)
    ax.set_xlabel("epoch")
axs[0].set_ylabel("loss = −(sum rate)/K"); axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "losses.png"), dpi=150); plt.close(fig)

# ---------------------------------------------------------------- post: CSI, noise, shots
if POST:
    by = defaultdict(list)
    for r in POST:
        by[(r["task"][0], r["task"][1])].append(r)
    P("## Imperfect CSI, K = Nt = 8 (normalised by WMMSE on the true channel)\n")
    ses = ["0.0", "0.01", "0.05", "0.1", "0.15", "0.2"]
    P("| σe² | " + " | ".join(ses) + " |\n|---|" + "---|" * len(ses))
    for a, lab in [("classical", "Classical NN"), ("qnn", "QNN")]:
        P(f"| {lab} | " + " | ".join(ms(np.array([r[a][se] for r in by[('csi', 8)]])) for se in ses) + " |")
    P("| *paper Classical* | – | *0.9071* | *0.9008* | *0.8931* | *0.8859* | *0.8789* |")
    P("| *paper QNN* | – | *0.9202* | *0.9139* | *0.9062* | *0.8988* | *0.8917* |\n")

    P("## QNN under quantum noise (trained noiseless, noise at test only; channel on every qubit after embedding and after each layer)\n")
    ps = [0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
    P("| K | ideal | 1000 shots | " + " | ".join(f"BF p={p}" for p in ps) + " | " + " | ".join(f"Dep p={p}" for p in ps) + " |")
    P("|---|---|---|" + "---|" * 2 * len(ps))
    for K in [4, 6, 8, 10]:
        rs = by[("noise", K)]
        P(f"| {K} | {ms(np.array([r['ideal'] for r in rs]))} | {ms(np.array([r['shots1000'] for r in rs]))} | "
          + " | ".join(ms(np.array([r[f'bitflip_{p}'] for r in rs])) for p in ps) + " | "
          + " | ".join(ms(np.array([r[f'depol_{p}'] for r in rs])) for p in ps) + " |")
    P("\nPaper, K=8: depol 0.9189 (p=.01) 0.9123 (.1) 0.8941 (.2) 0.8779 (.3) 0.8674 (.5); "
      "bit-flip 0.9187 (.01) 0.8937 (.1) 0.8714 (.2) 0.8674 (.3) 0.8658 (.5)\n")
    P("## QCNN evaluated with 1000 measurement shots (trained with exact expectations)\n")
    P("| K | " + " | ".join(str(K) for K in KS) + " |\n|---|" + "---|" * len(KS))
    P("| exact | " + " | ".join(ms(table['QCNN'][i]) for i, K in enumerate(KS)) + " |")
    P("| 1000 shots | " + " | ".join(ms(np.array([r["shots1000"] for r in by[("qcnn_shots", K)]])) for K in KS) + " |\n")

    allp = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for nk, lab, c in [("bitflip", "Bit flip", "#2a78d6"), ("depol", "Depolarising", "#eb6834")]:
        rs = by[("noise", 8)]
        axs[0].plot(allp, [np.mean([r[f"mse_{nk}_{p}"] for r in rs]) for p in allp], color=c, lw=2, marker="o", ms=5, label=lab)
        axs[1].plot(allp, [np.mean([r[f"{nk}_{p}"] for r in rs]) for p in allp], color=c, lw=2, marker="o", ms=5, label=lab)
    axs[1].axhline(np.mean([r["ideal"] for r in by[("noise", 8)]]), color="#52514e", ls="--", lw=1, label="noiseless")
    axs[1].axhline(eq[8], color=COL["Equal-power RZF"], ls=":", lw=2, label="equal-power RZF")
    axs[0].set_xscale("log"); axs[0].set_yscale("log"); axs[1].set_xscale("log")
    axs[0].set_title("MSE of QNN output vs noiseless (K=8)", loc="left", fontsize=9)
    axs[1].set_title("Sum rate / WMMSE (K=8)", loc="left", fontsize=9)
    for a in axs:
        a.set_xlabel("error probability p"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "noise.png"), dpi=150); plt.close(fig)

open(os.path.join(RES, "tables.md"), "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out))
