"""Runs all training jobs of the reproduction in parallel (resumable: finished jobs are skipped).

  python run_experiments.py prep          # datasets + WMMSE reference (cached in data/)
  python run_experiments.py train [-j 24] # all training jobs -> results/<job>.json, models/<job>.pt
  python run_experiments.py post          # CSI-error, quantum-noise and shot-noise evaluations -> results/post.json
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hqnn import *  # noqa

DATA, RES, MOD = (os.path.join(HERE, d) for d in ("data", "results", "models"))
KS = [4, 6, 8, 10, 20]
SEEDS = [0, 1, 2]
N_TRAIN, N_TEST, EPOCHS, BS, LR = 10000, 1000, 150, 100, 1e-3


# ----------------------------------------------------------------------------- data
def data_path(K):
    return os.path.join(DATA, f"K{K}.pt")


def prep_one(K):
    torch.set_num_threads(1)
    if os.path.exists(data_path(K)):
        return K
    rng = np.random.default_rng(1000 + K)
    s_tr, b_tr = gen_channels(N_TRAIN, K, K, rng)
    s_te, b_te = gen_channels(N_TEST, K, K, rng)
    G_te = torch.as_tensor(to_g(s_te, b_te))
    t = time.time()
    r_w = wmmse(G_te, iters=1000)
    one = torch.full((N_TEST, K), 1.0 / K, dtype=torch.float64)
    r_eq = sum_rate(G_te, bf_from_pq(G_te, one, one))
    G_tr = to_g(s_tr, b_tr)
    scale = float(np.std(np.concatenate([G_tr.real, G_tr.imag])))
    torch.save(dict(s_tr=torch.as_tensor(s_tr), b_tr=torch.as_tensor(b_tr), s_te=torch.as_tensor(s_te),
                    b_te=torch.as_tensor(b_te), wmmse=r_w, eq_rzf=r_eq, scale=scale), data_path(K))
    print(f"K={K}: WMMSE {r_w.mean():.3f}  eq-power RZF ratio {r_eq.mean() / r_w.mean():.4f}  ({time.time() - t:.0f}s)",
          flush=True)
    return K


def load(K):
    d = torch.load(data_path(K))
    d["G_tr"] = torch.sqrt(d["b_tr"])[..., None] * d["s_tr"]
    d["G_te"] = torch.sqrt(d["b_te"])[..., None] * d["s_te"]
    return d


# ----------------------------------------------------------------------------- models
def build(job, K, feat=None):
    a = job.get("arch")
    Q, L = job.get("Q", 4), job.get("L", 2)
    if a == "classical":
        return ClassicalNN(K, K)
    if a == "qnn":
        return HybridQNN(K, K, Q=Q, L=L, embed=job.get("embed", "angle"), feat=feat)
    if a == "qnn_nocircuit":
        return HybridQNN(K, K, Q=Q, L=L, core="none")
    if a == "qcnn":
        return HybridQCNN(K, K, L=L, embed=job.get("embed", "amplitude"))
    if a == "qcnn_classicalfilter":
        return HybridQCNN(K, K, L=L, filt="classical")
    if a == "qcnn_quadfilter":
        return HybridQCNN(K, K, L=L, filt="quadratic")
    raise ValueError(a)


def train(model, d, K, seed, epochs=EPOCHS):
    g = torch.Generator().manual_seed(seed)
    x_all, G_all = to_input(d["G_tr"], d["scale"]), d["G_tr"]
    n_val = N_TRAIN // 5
    x_va, G_va, x_tr, G_tr = x_all[:n_val], G_all[:n_val], x_all[n_val:], G_all[n_val:]
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    hist = dict(train=[], val=[])
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr), generator=g)
        tot = 0.0
        for i in range(0, len(x_tr), BS):
            idx = perm[i:i + BS]
            loss = -rate_from_output(G_tr[idx], model(x_tr[idx]), K).mean() / K
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        hist["train"].append(tot / len(x_tr))
        hist["val"].append(evaluate(model, x_va, G_va, K).mean().item() * -1 / K)
    return hist


@torch.no_grad()
def evaluate(model, x, G, K, G_true=None):
    model.eval()
    return torch.cat([rate_from_output(G[i:i + 500], model(x[i:i + 500]), K,
                                       None if G_true is None else G_true[i:i + 500])
                      for i in range(0, len(x), 500)])


# ----------------------------------------------------------------------------- jobs
def job_list():
    jobs = []
    add = lambda **j: jobs.append(j)
    for K in KS:
        for s in SEEDS:
            add(arch="classical", K=K, seed=s)                       # also trains the transfer model
            add(arch="qnn", K=K, seed=s)
            add(arch="qcnn", K=K, seed=s)
            add(arch="qnn_nocircuit", K=K, seed=s)                   # ablation
            add(arch="qcnn_classicalfilter", K=K, seed=s)            # ablation
            add(arch="qcnn_quadfilter", K=K, seed=s)                 # ablation: same quadratic form, no circuit
            add(arch="qnn", K=K, seed=s, embed="amplitude")          # embedding table
            add(arch="classical", K=K, seed=s, embed="amplitude")    # -> transfer w/ amplitude embedding
            add(arch="qcnn", K=K, seed=s, embed="angle")
    for s in SEEDS:
        for L in [3, 4, 6]:
            add(arch="qnn", K=8, seed=s, L=L)
        for Q in [2, 6, 8]:
            add(arch="qnn", K=8, seed=s, Q=Q)
    return jobs


def job_name(j):
    extra = "".join(f"_{k}{j[k]}" for k in ("embed", "Q", "L") if k in j)
    return f"{j['arch']}_K{j['K']}_s{j['seed']}{extra}"


def run_job(j):
    torch.set_num_threads(1)
    name = job_name(j)
    out = os.path.join(RES, name + ".json")
    if os.path.exists(out):
        return name, "cached"
    t0 = time.time()
    K, s = j["K"], j["seed"]
    d = load(K)
    x_te = to_input(d["G_te"], d["scale"])
    ref = d["wmmse"].mean().item()
    torch.manual_seed(s)
    res = dict(job=j)
    if j["arch"] == "classical" and "embed" in j:  # transfer-only variant (reuse base classical model)
        base = os.path.join(MOD, job_name(dict(arch="classical", K=K, seed=s)) + ".pt")
        if not os.path.exists(base):
            return name, "waiting-for-base"
        clf = ClassicalNN(K, K)
        clf.load_state_dict(torch.load(base))
    else:
        clf = build(j, K)
        res["n_params"] = n_params(clf)
        res["hist"] = train(clf, d, K, s)
        r = evaluate(clf, x_te, d["G_te"], K)
        res["ratio"] = r.mean().item() / ref
        torch.save(clf.state_dict(), os.path.join(MOD, name + ".pt"))
    if j["arch"] == "classical":  # transfer learning: frozen pretrained CNN+BN, train FC1 + PQC + FC2
        for p in clf.feat.parameters():
            p.requires_grad_(False)
        clf.feat.eval()
        torch.manual_seed(100 + s)
        tl = HybridQNN(K, K, feat=clf.feat, embed=j.get("embed", "angle"))
        tl.feat.train = lambda mode=True: tl.feat  # keep frozen BN in eval mode
        res["transfer_n_params"] = n_params(tl)
        res["transfer_hist"] = train(tl, d, K, s)
        res["transfer_ratio"] = evaluate(tl, x_te, d["G_te"], K).mean().item() / ref
        torch.save(tl.state_dict(), os.path.join(MOD, name + "_transfer.pt"))
    res["time_s"] = time.time() - t0
    json.dump(res, open(out, "w"))
    return name, f"{time.time() - t0:.0f}s ratio={res.get('ratio', res.get('transfer_ratio')):.4f}"


# ----------------------------------------------------------------------------- post-hoc evaluations
@torch.no_grad()
def post_job(task):
    torch.set_num_threads(1)
    kind, K, s = task
    d = load(K)
    x_te, G_te, ref = to_input(d["G_te"], d["scale"]), d["G_te"], d["wmmse"].mean().item()
    out = dict(task=list(task))
    if kind == "csi":  # h = h_hat + dh on the small-scale fading; NN and beamformer use h_hat
        rng = np.random.default_rng(7)
        for arch in ["classical", "qnn"]:
            m = build(dict(arch=arch), K)
            m.load_state_dict(torch.load(os.path.join(MOD, f"{arch}_K{K}_s{s}.pt")))
            out[arch] = {}
            for se in [0.0, 0.01, 0.05, 0.1, 0.15, 0.2]:
                dh = math.sqrt(se / 2) * torch.as_tensor(rng.standard_normal(d["s_te"].shape)
                                                          + 1j * rng.standard_normal(d["s_te"].shape))
                G_true = torch.sqrt(d["b_te"])[..., None] * (d["s_te"] + dh)
                ref_true = wmmse(G_true, iters=300).mean().item()
                out[arch][str(se)] = evaluate(m, x_te, G_te, K, G_true).mean().item() / ref_true
    elif kind == "noise":  # QNN trained noiselessly, tested with noisy / finite-shot circuits
        m = build(dict(arch="qnn"), K)
        m.load_state_dict(torch.load(os.path.join(MOD, f"qnn_K{K}_s{s}.pt")))
        m.eval()
        _, c0 = m(x_te, return_q=True)
        out["ideal"] = evaluate(m, x_te, G_te, K).mean().item() / ref
        m.pqc.shots = 1000
        torch.manual_seed(0)
        out["shots1000"] = evaluate(m, x_te, G_te, K).mean().item() / ref
        m.pqc.shots = None
        for nk in ["bitflip", "depol"]:
            for p in [0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]:
                m.pqc.noise = (nk, p)
                _, c = m(x_te, return_q=True)
                out[f"{nk}_{p}"] = evaluate(m, x_te, G_te, K).mean().item() / ref
                out[f"mse_{nk}_{p}"] = ((c - c0) ** 2).mean().item()
        m.pqc.noise = None
    elif kind == "qcnn_shots":
        m = build(dict(arch="qcnn"), K)
        m.load_state_dict(torch.load(os.path.join(MOD, f"qcnn_K{K}_s{s}.pt")))
        m.filt.shots = 1000
        torch.manual_seed(0)
        out["shots1000"] = evaluate(m, x_te, G_te, K).mean().item() / ref
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "train", "post"])
    ap.add_argument("-j", type=int, default=24)
    a = ap.parse_args()
    for p in (DATA, RES, MOD):
        os.makedirs(p, exist_ok=True)
    with Pool(a.j) as pool:
        if a.stage == "prep":
            list(pool.imap_unordered(prep_one, KS))
        elif a.stage == "train":
            jobs = job_list()
            first = [j for j in jobs if not (j["arch"] == "classical" and "embed" in j)]
            second = [j for j in jobs if j["arch"] == "classical" and "embed" in j]
            jobs = sorted(first, key=lambda j: -j["K"]) + second  # longest first
            # transfer-amplitude jobs need the base classical model -> run them after the first wave
            for wave in (sorted(first, key=lambda j: -j["K"]), second):
                for i, (n, msg) in enumerate(pool.imap_unordered(run_job, wave)):
                    print(f"[{i + 1}/{len(wave)}] {n}: {msg}", flush=True)
        else:
            tasks = [("csi", 8, s) for s in SEEDS] + [("noise", K, s) for K in [4, 6, 8, 10] for s in SEEDS] \
                    + [("qcnn_shots", K, s) for K in KS for s in SEEDS]
            res = list(pool.imap_unordered(post_job, tasks))
            json.dump(res, open(os.path.join(RES, "post.json"), "w"))
            print("post done", len(res))


if __name__ == "__main__":
    main()
