"""Part-2 "practical benefit" experiments for the arXiv:2408.04747 reproduction.

  python practical_experiments.py prep          # WMMSE refs for train subsets + shifted test sets (cached)
  python practical_experiments.py train -j 14   # RL baselines + data-efficiency jobs (resumable)
  python practical_experiments.py eval          # shot budget + distribution shift on saved models
  python practical_experiments.py latency       # WMMSE-iteration trace + single-thread CPU latency

Results -> results/practical/*.json.  Re-uses data/, models/ and helpers from run_experiments.py.

Experiments
  E1 RL vs differentiable training: the same CNN (and QNN) trained with REINFORCE (Gaussian policy on the
     logits, batch-mean baseline) and with one-step DDPG (actor + reward critic, replay buffer), with the same
     data, batch size and number of rate evaluations as the paper's unsupervised "-sum-rate" training.
  E2 Data efficiency: train on N in {100, 500, 2000} channels for a fixed 12,000 Adam steps (the paper's
     budget); report test ratio and train-test generalisation gap.
  E3 Shot budget: QNN / QCNN evaluated with S shots per circuit.
  E4 Distribution shift: models trained at 30 dBm, i.i.d. Rayleigh; tested at 20/40 dBm and with
     exponentially correlated BS antennas (rho = 0.7).
  E5 Latency: WMMSE rate vs iteration count; per-channel CPU time of every method (1 thread).
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hqnn import *  # noqa
from run_experiments import load, build, evaluate, MOD, DATA, BS, LR, EPOCHS, N_TRAIN  # noqa

OUT = os.path.join(HERE, "results", "practical")
SEEDS = [0, 1, 2]
N_VAL = N_TRAIN // 5


def ratio(r, ref):
    return r.mean().item() / ref


# ----------------------------------------------------------------------------- prep
def prep_one(K):
    torch.set_num_threads(1)
    path = os.path.join(DATA, f"practical_K{K}.pt")
    if os.path.exists(path):
        return K
    d = load(K)
    t = time.time()
    G_sub = d["G_tr"][N_VAL:N_VAL + 2000]
    out = dict(wmmse_trsub=wmmse(G_sub, iters=500))
    rng = np.random.default_rng(5000 + K)
    shifts = {}
    for name, kw in [("P20", dict(p_dbm=20.0)), ("P40", dict(p_dbm=40.0)), ("corr07", dict())]:
        s, b = gen_channels(1000, K, K, rng, **kw)
        if name == "corr07":
            rho = 0.7
            R = rho ** np.abs(np.subtract.outer(np.arange(K), np.arange(K)))
            Lc = np.linalg.cholesky(R)
            s = s @ Lc.T  # rows h_k = L z  -> E[h h^H] = R
        G = torch.as_tensor(to_g(s, b))
        one = torch.full((1000, K), 1.0 / K, dtype=torch.float64)
        shifts[name] = dict(G=G, wmmse=wmmse(G, iters=500), eq_rzf=sum_rate(G, bf_from_pq(G, one, one)))
    out["shifts"] = shifts
    torch.save(out, path)
    print(f"prep K={K} done ({time.time() - t:.0f}s)", flush=True)
    return K


# ----------------------------------------------------------------------------- RL helpers
def logits(model, x):
    if isinstance(model, ClassicalNN):
        return model.fc(model.feat(x[..., None]))
    c = torch.tanh(model.fc1(model.feat(x[..., None])))
    if model.core == "quantum":
        c = model.pqc(c * math.pi / 2 if model.embed == "angle" else c)
    return model.fc2(c)


def train_reinforce(model, d, K, seed):
    g = torch.Generator().manual_seed(seed)
    x_all, G_all = to_input(d["G_tr"], d["scale"]), d["G_tr"]
    x_va, G_va, x_tr, G_tr = x_all[:N_VAL], G_all[:N_VAL], x_all[N_VAL:], G_all[N_VAL:]
    log_std = nn.Parameter(torch.full((2 * K,), math.log(0.5)))
    opt = torch.optim.Adam(list(model.parameters()) + [log_std], lr=LR)
    hist = dict(val=[], std=[])
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(x_tr), generator=g)
        for i in range(0, len(x_tr), BS):
            idx = perm[i:i + BS]
            mu = logits(model, x_tr[idx])
            std = log_std.exp()
            u = (mu + std * torch.randn_like(mu)).detach()
            with torch.no_grad():
                r = rate_from_output(G_tr[idx], torch.sigmoid(u), K).float() / K
                adv = (r - r.mean()) / (r.std() + 1e-8)
            logp = (-0.5 * ((u - mu) / std) ** 2 - log_std).sum(-1)
            loss = -(adv * logp).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        hist["val"].append(evaluate(model, x_va, G_va, K).mean().item() / K)
        hist["std"].append(log_std.exp().mean().item())
    return hist


class Critic(nn.Module):
    def __init__(self, K, h=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(K * 2 * K + 2 * K, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, 1))

    def forward(self, x, a):
        return self.net(torch.cat([x.flatten(1), a], -1)).squeeze(-1)


def train_ddpg(model, d, K, seed, noise=0.1, cap=200_000):
    g = torch.Generator().manual_seed(seed)
    x_all, G_all = to_input(d["G_tr"], d["scale"]), d["G_tr"]
    x_va, G_va, x_tr, G_tr = x_all[:N_VAL], G_all[:N_VAL], x_all[N_VAL:], G_all[N_VAL:]
    critic = Critic(K)
    opt_a = torch.optim.Adam(model.parameters(), lr=1e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=1e-3)
    buf_i = torch.zeros(cap, dtype=torch.long)
    buf_a = torch.zeros(cap, 2 * K)
    buf_r = torch.zeros(cap)
    n, ptr = 0, 0
    hist = dict(val=[], critic_mse=[])
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(x_tr), generator=g)
        cm = 0.0
        for i in range(0, len(x_tr), BS):
            idx = perm[i:i + BS]
            with torch.no_grad():  # interact: one action per channel
                a = (model(x_tr[idx]) + noise * torch.randn(len(idx), 2 * K)).clamp(1e-3, 1.0)
                r = rate_from_output(G_tr[idx], a, K).float() / K
            j = (torch.arange(len(idx)) + ptr) % cap
            buf_i[j], buf_a[j], buf_r[j] = idx, a, r
            ptr, n = (ptr + len(idx)) % cap, min(n + len(idx), cap)
            b = torch.randint(0, n, (BS,), generator=g)  # critic: one-step => target is the reward
            lc = ((critic(x_tr[buf_i[b]], buf_a[b]) - buf_r[b]) ** 2).mean()
            opt_c.zero_grad()
            lc.backward()
            opt_c.step()
            cm += lc.item()
            la = -critic(x_tr[idx], model(x_tr[idx])).mean()  # actor: ascend the critic
            opt_a.zero_grad()
            la.backward()
            opt_a.step()
        hist["val"].append(evaluate(model, x_va, G_va, K).mean().item() / K)
        hist["critic_mse"].append(cm / (len(x_tr) // BS))
    return hist


class SoftmaxPolicy(nn.Module):
    """Tuned DDPG actor: outputs already-normalised powers (softmax over users for p and for q), which removes
    the scale direction along which a sigmoid actor drifts into saturation (= equal power)."""

    def __init__(self, base, K):
        super().__init__()
        self.base, self.K = base, K

    def forward(self, x, noise=0.0):
        z = logits(self.base, x)
        if noise:
            z = z + noise * torch.randn_like(z)
        return torch.cat([torch.softmax(z[:, :self.K], -1), torch.softmax(z[:, self.K:], -1)], -1)


def train_ddpg_softmax(model, d, K, seed, noise=0.3, cap=200_000):
    g = torch.Generator().manual_seed(seed)
    x_all, G_all = to_input(d["G_tr"], d["scale"]), d["G_tr"]
    x_va, G_va, x_tr, G_tr = x_all[:N_VAL], G_all[:N_VAL], x_all[N_VAL:], G_all[N_VAL:]
    critic = Critic(K)
    opt_a = torch.optim.Adam(model.parameters(), lr=1e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=1e-3)
    buf_i = torch.zeros(cap, dtype=torch.long)
    buf_a = torch.zeros(cap, 2 * K)
    buf_r = torch.zeros(cap)
    n, ptr = 0, 0
    hist = dict(val=[], critic_mse=[])
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(x_tr), generator=g)
        cm = 0.0
        for i in range(0, len(x_tr), BS):
            idx = perm[i:i + BS]
            with torch.no_grad():
                a = model(x_tr[idx], noise=noise)
                r = rate_from_output(G_tr[idx], a, K).float() / K
            j = (torch.arange(len(idx)) + ptr) % cap
            buf_i[j], buf_a[j], buf_r[j] = idx, a * K, r
            ptr, n = (ptr + len(idx)) % cap, min(n + len(idx), cap)
            b = torch.randint(0, n, (BS,), generator=g)
            lc = ((critic(x_tr[buf_i[b]], buf_a[b]) - buf_r[b]) ** 2).mean()
            opt_c.zero_grad()
            lc.backward()
            opt_c.step()
            cm += lc.item()
            la = -critic(x_tr[idx], model(x_tr[idx]) * K).mean()
            opt_a.zero_grad()
            la.backward()
            opt_a.step()
        hist["val"].append(evaluate(model, x_va, G_va, K).mean().item() / K)
        hist["critic_mse"].append(cm / (len(x_tr) // BS))
    return hist


def train_steps(model, x_tr, G_tr, K, seed, steps=12000, bs=BS):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    n, it = len(x_tr), 0
    bs = min(bs, n)
    while it < steps:
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            loss = -rate_from_output(G_tr[idx], model(x_tr[idx]), K).mean() / K
            opt.zero_grad()
            loss.backward()
            opt.step()
            it += 1
            if it >= steps:
                break


# ----------------------------------------------------------------------------- jobs
def job_list():
    jobs = []
    for K in [8, 20]:
        for s in SEEDS:
            for alg in ["reinforce", "ddpg", "ddpgsm"]:
                jobs.append(dict(kind="rl", alg=alg, arch="classical", K=K, seed=s))
            jobs.append(dict(kind="rl", alg="reinforce", arch="qnn", K=K, seed=s))
            for N in [100, 500, 2000]:
                for a in ["classical", "qnn", "qnn_nocircuit", "qcnn", "qcnn_quadfilter"]:
                    jobs.append(dict(kind="data", arch=a, K=K, seed=s, N=N))
    return jobs


def job_name(j):
    if j["kind"] == "rl":
        return f"rl_{j['alg']}_{j['arch']}_K{j['K']}_s{j['seed']}"
    return f"data_{j['arch']}_K{j['K']}_N{j['N']}_s{j['seed']}"


def run_job(j):
    torch.set_num_threads(1)
    name = job_name(j)
    out = os.path.join(OUT, name + ".json")
    if os.path.exists(out):
        return name, "cached"
    t0 = time.time()
    K, s = j["K"], j["seed"]
    d = load(K)
    x_te = to_input(d["G_te"], d["scale"])
    ref = d["wmmse"].mean().item()
    torch.manual_seed(s)
    model = build(dict(arch=j["arch"]), K)
    res = dict(job=j, n_params=n_params(model))
    if j["kind"] == "rl":
        if j["alg"] == "ddpgsm":
            model = SoftmaxPolicy(model, K)
        fn = dict(reinforce=train_reinforce, ddpg=train_ddpg, ddpgsm=train_ddpg_softmax)[j["alg"]]
        res["hist"] = fn(model, d, K, s)
        res["ratio"] = ratio(evaluate(model, x_te, d["G_te"], K), ref)
        torch.save(model.state_dict(), os.path.join(MOD, name + ".pt"))
    else:
        pr = torch.load(os.path.join(DATA, f"practical_K{K}.pt"))
        G_sub = d["G_tr"][N_VAL:N_VAL + j["N"]]
        x_sub = to_input(G_sub, d["scale"])
        train_steps(model, x_sub, G_sub, K, s)
        res["ratio"] = ratio(evaluate(model, x_te, d["G_te"], K), ref)
        res["train_ratio"] = evaluate(model, x_sub, G_sub, K).mean().item() / pr["wmmse_trsub"][:j["N"]].mean().item()
    res["time_s"] = time.time() - t0
    json.dump(res, open(out, "w"))
    return name, f"{res['time_s']:.0f}s ratio={res['ratio']:.4f}"


# ----------------------------------------------------------------------------- evaluation of saved models
def load_model(arch, K, s):
    m = build(dict(arch=arch), K)
    m.load_state_dict(torch.load(os.path.join(MOD, f"{arch}_K{K}_s{s}.pt")))
    m.eval()
    return m


@torch.no_grad()
def eval_job(task):
    torch.set_num_threads(1)
    kind, K, s = task
    d = load(K)
    x_te, G_te, ref = to_input(d["G_te"], d["scale"]), d["G_te"], d["wmmse"].mean().item()
    out = dict(task=list(task))
    if kind == "shots":
        for arch in ["qnn", "qcnn"]:
            m = load_model(arch, K, s)
            pqc = m.pqc if arch == "qnn" else m.filt
            out[arch] = {"exact": ratio(evaluate(m, x_te, G_te, K), ref)}
            for S in [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024]:
                pqc.shots = S
                torch.manual_seed(0)
                out[arch][str(S)] = ratio(evaluate(m, x_te, G_te, K), ref)
            pqc.shots = None
    else:  # shift
        pr = torch.load(os.path.join(DATA, f"practical_K{K}.pt"))
        conds = {"nominal": dict(G=G_te, wmmse=d["wmmse"], eq_rzf=d["eq_rzf"]), **pr["shifts"]}
        for arch in ["classical", "qnn", "qnn_nocircuit", "qcnn", "qcnn_quadfilter"]:
            m = load_model(arch, K, s)
            out[arch] = {c: ratio(evaluate(m, to_input(v["G"], d["scale"]), v["G"], K), v["wmmse"].mean().item())
                         for c, v in conds.items()}
        out["eq_rzf"] = {c: v["eq_rzf"].mean().item() / v["wmmse"].mean().item() for c, v in conds.items()}
    return out


# ----------------------------------------------------------------------------- latency
@torch.no_grad()
def wmmse_trace(G, iters, P=1.0, n_bisect=60):
    """Single init (equal-power RZF), returns mean sum rate after every iteration (index 0 = init)."""
    B, K, Nt = G.shape
    Hm = G.conj()
    one = torch.full((B, K), 1.0 / K, dtype=torch.float64)
    V = bf_from_pq(G, one, one)
    rates = [sum_rate(G, V).mean().item()]
    for _ in range(iters):
        V = _wmmse_step(G, Hm, V, P, n_bisect)
        rates.append(sum_rate(G, V).mean().item())
    return rates


def _wmmse_step(G, Hm, V, P, n_bisect):
    B = G.shape[0]
    HV = Hm @ V
    dd = torch.diagonal(HV, dim1=1, dim2=2)
    u = dd / ((HV.abs() ** 2).sum(-1) + 1.0)
    w = 1.0 / (1.0 - (u.conj() * dd).real).clamp_min(1e-12)
    a = w * u.abs() ** 2
    A = torch.einsum("bk,bki,bkj->bij", a.to(CDT), G, G.conj())
    lam, Qm = torch.linalg.eigh(A)
    C = Qm.conj().transpose(1, 2) @ (G.transpose(1, 2) * (u * w)[:, None, :])
    c2 = (C.abs() ** 2).sum(-1)
    pw = lambda mu: (c2 / (lam.clamp_min(0) + mu[:, None]) ** 2).sum(-1)
    lo = torch.zeros(B, dtype=torch.float64)
    hi = torch.sqrt(c2.sum(-1) / P) + 1e-9
    need = pw(torch.full((B,), 1e-12, dtype=torch.float64)) > P
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        big = pw(mid) > P
        lo = torch.where(big, mid, lo)
        hi = torch.where(big, hi, mid)
    mu = torch.where(need, hi, torch.zeros_like(hi))
    return Qm @ (C / (lam.clamp_min(0) + mu[:, None]).to(CDT)[..., None])


def timeit(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


@torch.no_grad()
def latency():
    torch.set_num_threads(1)
    res = {}
    for K in [8, 20]:
        d = load(K)
        G_te, ref = d["G_te"], d["wmmse"].mean().item()
        x_te = to_input(G_te, d["scale"])
        tr = wmmse_trace(G_te, 300)
        r = dict(wmmse_trace=[v / ref for v in tr])
        g1, x1 = G_te[:1], x_te[:1]
        Hm = g1.conj()
        one1 = torch.full((1, K), 1.0 / K, dtype=torch.float64)
        V0 = bf_from_pq(g1, one1, one1)
        t_iter = timeit(lambda: _wmmse_step(g1, Hm, V0, 1.0, 60), 300)
        r["wmmse_iter_ms"] = 1e3 * t_iter
        r["rzf_ms"] = 1e3 * timeit(lambda: sum_rate(g1, bf_from_pq(g1, one1, one1)), 500)
        r["recon_ms"] = 1e3 * timeit(lambda: bf_from_pq(g1, one1, one1), 500)
        for arch in ["classical", "qnn", "qnn_nocircuit", "qcnn", "qcnn_quadfilter"]:
            m = load_model(arch, K, 0)
            r[f"{arch}_net_ms"] = 1e3 * timeit(lambda: m(x1), 500)
            r[f"{arch}_total_ms"] = 1e3 * timeit(
                lambda: bf_from_pq(g1, *outputs_to_pq(m(x1).double(), K)), 500)
            xb = x_te
            r[f"{arch}_batch1000_per_ch_us"] = 1e6 * timeit(
                lambda: bf_from_pq(G_te, *outputs_to_pq(m(xb).double(), K)), 10) / len(xb)
        r["wmmse_batch1000_per_iter_per_ch_us"] = 1e6 * timeit(
            lambda: _wmmse_step(G_te, G_te.conj(), bf_from_pq(G_te, torch.full((1000, K), 1.0 / K,
                                                                              dtype=torch.float64),
                                                                 torch.full((1000, K), 1.0 / K,
                                                                            dtype=torch.float64)),
                                1.0, 60), 5) / 1000
        res[K] = r
        print(K, {k: (v if not isinstance(v, list) else [round(x, 4) for x in v[:6]]) for k, v in r.items()},
              flush=True)
    json.dump(res, open(os.path.join(OUT, "latency.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "train", "eval", "latency"])
    ap.add_argument("-j", type=int, default=14)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "latency":
        return latency()
    with Pool(a.j) as pool:
        if a.stage == "prep":
            list(pool.imap_unordered(prep_one, [8, 20]))
        elif a.stage == "train":
            jobs = sorted(job_list(), key=lambda j: (-j["K"], j["kind"] != "rl"))
            for i, (n, msg) in enumerate(pool.imap_unordered(run_job, jobs)):
                print(f"[{i + 1}/{len(jobs)}] {n}: {msg}", flush=True)
        else:
            tasks = [("shots", K, s) for K in [8, 20] for s in SEEDS] + \
                    [("shift", K, s) for K in [8, 20] for s in SEEDS]
            res = list(pool.imap_unordered(eval_job, tasks))
            json.dump(res, open(os.path.join(OUT, "eval.json"), "w"))
            print("eval done", len(res))


if __name__ == "__main__":
    main()
