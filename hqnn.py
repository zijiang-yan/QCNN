"""Core library for reproducing arXiv:2408.04747
"Hybrid Quantum-Classical Neural Networks for Downlink Beamforming Optimization".

Everything is in normalised units: g_k = sqrt(P) h_k / sigma, so total power = 1 and noise = 1.

Contents
  * channel generation (path loss 128.1+37.6log10(d), Rayleigh, 20 MHz, -174 dBm/Hz, 30 dBm)
  * beamformer recovery from (p, q) power vectors  (Bjornson et al. 2014 optimal structure)
  * sum rate, WMMSE baseline (Shi et al. 2011)
  * batched real-valued statevector / density-matrix simulator of the paper's PQC
    (H + Ry angle embedding or amplitude embedding, L x [CNOT chain + Ry], <Z> measurement),
    bit-flip / depolarising noise channels and finite-shot sampling
  * the four networks of the paper (classical CNN, hybrid QNN, QNN transfer, hybrid QCNN)
    plus two classical ablations (QNN with the circuit removed, QCNN with a classical patch filter)
"""
import math
from functools import reduce

import numpy as np
import torch
import torch.nn as nn

CDT = torch.complex128


# ----------------------------------------------------------------------------- channel
def gen_channels(n, K, Nt, rng, d_min=0.1, d_max=0.5, bw=20e6, n0_dbm_hz=-174.0, p_dbm=30.0):
    """Returns small-scale fading (n,K,Nt) complex and large-scale SNR gain beta (n,K).
    Normalised channel g = sqrt(beta) * small. Users uniform over the annulus 100-500 m."""
    r = np.sqrt(rng.uniform(d_min ** 2, d_max ** 2, size=(n, K)))
    pl_db = 128.1 + 37.6 * np.log10(r)
    noise_dbm = n0_dbm_hz + 10 * np.log10(bw)
    beta = 10 ** ((p_dbm - pl_db - noise_dbm) / 10)
    small = (rng.standard_normal((n, K, Nt)) + 1j * rng.standard_normal((n, K, Nt))) / np.sqrt(2)
    return small, beta


def to_g(small, beta):
    return np.sqrt(beta)[..., None] * small


# ----------------------------------------------------------------------------- beamforming / rate
def bf_from_pq(G, p, q):
    """G (B,K,Nt) complex, row k = g_k. p,q (B,K) >=0, each summing to 1.
    w_k = sqrt(p_k) (I + sum_j q_j g_j g_j^H)^-1 g_k / ||.||  -> W (B,Nt,K)."""
    B, K, Nt = G.shape
    A = torch.eye(Nt, dtype=G.dtype).expand(B, Nt, Nt) + torch.einsum(
        "bk,bki,bkj->bij", q.to(G.dtype), G, G.conj())
    U = torch.linalg.solve(A, G.transpose(1, 2))
    U = U / torch.linalg.vector_norm(U, dim=1, keepdim=True)
    return U * torch.sqrt(p).to(G.dtype)[:, None, :]


def sum_rate(G, W):
    S = (G.conj() @ W).abs() ** 2  # S[b,k,j] = |g_k^H w_j|^2
    sig = torch.diagonal(S, dim1=1, dim2=2)
    return torch.log2(1 + sig / (S.sum(-1) - sig + 1.0)).sum(-1)


def outputs_to_pq(s, K):
    # floor: a saturated sigmoid (exactly 0) would give p_k = 0 and an infinite d sqrt(p_k)/dp_k -> NaN
    p, q = s[:, :K] + 1e-8, s[:, K:] + 1e-8
    return p / p.sum(-1, keepdim=True), q / q.sum(-1, keepdim=True)


def rate_from_output(G, s, K, G_true=None):
    p, q = outputs_to_pq(s.double(), K)
    W = bf_from_pq(G, p, q)
    return sum_rate(G if G_true is None else G_true, W)


@torch.no_grad()
def wmmse(G, P=1.0, iters=500, n_bisect=60):
    """Batched WMMSE (Shi et al. 2011) for MISO BC with sum-power P and unit noise.
    Two initialisations (MRT, equal-power RZF); best per sample is returned. G: (B,K,Nt) complex128."""
    B, K, Nt = G.shape
    Hm = G.conj()
    ones = torch.full((B, K), 1.0 / K, dtype=torch.float64)
    inits = [G.transpose(1, 2).clone(), bf_from_pq(G, ones, ones)]
    best = None
    for V in inits:
        V = V * math.sqrt(P) / torch.linalg.vector_norm(V, dim=(1, 2), keepdim=True)
        for _ in range(iters):
            HV = Hm @ V
            d = torch.diagonal(HV, dim1=1, dim2=2)
            u = d / ((HV.abs() ** 2).sum(-1) + 1.0)
            w = 1.0 / (1.0 - (u.conj() * d).real).clamp_min(1e-12)
            a = w * u.abs() ** 2
            A = torch.einsum("bk,bki,bkj->bij", a.to(CDT), G, G.conj())
            lam, Q = torch.linalg.eigh(A)
            C = Q.conj().transpose(1, 2) @ (G.transpose(1, 2) * (u * w)[:, None, :])
            c2 = (C.abs() ** 2).sum(-1)  # (B,Nt)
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
            V = Q @ (C / (lam.clamp_min(0) + mu[:, None]).to(CDT)[..., None])
        r = sum_rate(G, V)
        best = r if best is None else torch.maximum(best, r)
    return best


# ----------------------------------------------------------------------------- quantum simulator
def _bits(Q):
    idx = np.arange(2 ** Q)
    return np.stack([(idx >> (Q - 1 - i)) & 1 for i in range(Q)], 1)  # qubit 0 = MSB (PennyLane order)


def _perm_flip(Q, i, ctrl=None):
    """Basis-index permutation implementing X on qubit i (optionally controlled on qubit ctrl)."""
    b = _bits(Q).copy()
    mask = np.ones(len(b), bool) if ctrl is None else b[:, ctrl] == 1
    b[mask, i] ^= 1
    return torch.as_tensor((b * (1 << np.arange(Q - 1, -1, -1))).sum(1))


class PQC(nn.Module):
    """Embedding -> L x [CNOT(0,1) CNOT(1,2) ... ; Ry(theta_l,i) on every qubit] -> <Z_i>.
    All gates are real, so the state is kept as a real vector (exact, not an approximation).
    `noise=(kind,p)` applies a single-qubit channel on every qubit after the embedding and after every layer;
    `shots=n` replaces exact expectations with n-shot estimates."""

    def __init__(self, Q, L, embed="angle"):
        super().__init__()
        self.Q, self.L, self.embed, self.d = Q, L, embed, 2 ** Q
        self.theta = nn.Parameter(torch.empty(L, Q).uniform_(-2 * math.pi, 2 * math.pi))
        C = torch.eye(self.d, dtype=torch.float64)
        for i in range(Q - 1):  # chain applied in order 0->1, 1->2, ...
            C = torch.eye(self.d, dtype=torch.float64)[_perm_flip(Q, i + 1, ctrl=i)] @ C
        self.register_buffer("C", C.float())
        self.register_buffer("Z", torch.as_tensor(1 - 2 * _bits(Q), dtype=torch.float32))  # (d,Q)
        self.xperm = [_perm_flip(Q, i) for i in range(Q)]
        self.noise, self.shots = None, None

    @property
    def n_in(self):
        return self.Q if self.embed == "angle" else self.d

    def _layers(self):
        c, s = torch.cos(self.theta / 2), torch.sin(self.theta / 2)
        R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)  # (L,Q,2,2)
        return [reduce(torch.kron, [R[l, i] for i in range(self.Q)]) @ self.C for l in range(self.L)]

    def _embed(self, x):
        if self.embed == "angle":  # Ry(x) H |0> on every qubit
            c, s = torch.cos(x / 2), torch.sin(x / 2)
            v = torch.stack([c - s, s + c], -1) / math.sqrt(2)  # (B,Q,2)
            psi = v[:, 0]
            for i in range(1, self.Q):
                psi = (psi[:, :, None] * v[:, i, None, :]).reshape(x.shape[0], -1)
            return psi
        return x / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-8)  # amplitude

    def _channel(self, rho):
        kind, p = self.noise
        for i in range(self.Q):
            P_ = self.xperm[i]
            X = rho[:, P_][:, :, P_]
            if kind == "bitflip":
                rho = (1 - p) * rho + p * X
            else:  # depolarising: X, Y, Z each with prob p/3 (Y rho Y^dag = XZ rho ZX, real)
                z = self.Z[:, i]
                Zr = z[:, None] * rho * z[None, :]
                Yr = (z[:, None] * rho * z[None, :])[:, P_][:, :, P_]
                rho = (1 - p) * rho + p / 3 * (X + Yr + Zr)
        return rho

    def forward(self, x):
        psi = self._embed(x)
        Us = self._layers()
        if self.noise is None:
            for U in Us:
                psi = psi @ U.T
            probs = psi ** 2
        else:
            rho = self._channel(psi[:, :, None] * psi[:, None, :])
            for U in Us:
                rho = self._channel(U @ rho @ U.T)
            probs = torch.diagonal(rho, dim1=1, dim2=2)
        if self.shots:
            pr = probs.detach().clamp_min(0)
            idx = torch.multinomial(pr / pr.sum(-1, keepdim=True), self.shots, replacement=True)
            return self.Z[idx].mean(1)
        return probs @ self.Z


# ----------------------------------------------------------------------------- networks
def to_input(G, scale):
    """(B,K,Nt) complex -> (B,K,2Nt) real  [Re | Im], divided by a global scale."""
    return (torch.cat([G.real, G.imag], -1) / scale).float()


class ConvFeat(nn.Module):
    """Conv2d(in_ch->F, m x m, pad 1, stride 1) -> ReLU -> BN -> Flatten (Table I of the paper)."""

    def __init__(self, in_ch, F=8, m=3):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_ch, F, m, padding=1), nn.ReLU(),
                                 nn.BatchNorm2d(F, momentum=0.1, eps=1e-5), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class ClassicalNN(nn.Module):
    def __init__(self, K, Nt, F=8, m=3):
        super().__init__()
        self.feat = ConvFeat(K, F, m)
        self.fc = nn.Linear(F * 2 * Nt * (4 - m), 2 * K)

    def forward(self, x):  # x (B,K,2Nt): K = input channels, image 2Nt x 1
        return torch.sigmoid(self.fc(self.feat(x[..., None])))


class HybridQNN(nn.Module):
    """CNN -> FC1 (tanh) -> PQC -> FC2 -> sigmoid.  core='quantum' | 'none' (ablation: circuit removed)."""

    def __init__(self, K, Nt, F=8, m=3, Q=4, L=2, embed="angle", core="quantum", feat=None):
        super().__init__()
        self.feat = feat if feat is not None else ConvFeat(K, F, m)
        self.core = core
        self.pqc = PQC(Q, L, embed) if core == "quantum" else None
        n_in = self.pqc.n_in if core == "quantum" else Q
        self.embed = embed
        self.fc1 = nn.Linear(F * 2 * Nt * (4 - m), n_in)
        self.fc2 = nn.Linear(Q, 2 * K)

    def forward(self, x, return_q=False):
        c = torch.tanh(self.fc1(self.feat(x[..., None])))
        if self.core == "quantum":
            c = self.pqc(c * math.pi / 2 if self.embed == "angle" else c)
        out = torch.sigmoid(self.fc2(c))
        return (out, c) if return_q else out


class PatchClassical(nn.Module):
    """Ablation for the quantum filter: same per-patch normalisation, then Linear(4->2) + tanh (10 params)."""

    def __init__(self, n_out=2):
        super().__init__()
        self.lin = nn.Linear(4, n_out)
        self.n_out = n_out

    def forward(self, x):
        return torch.tanh(self.lin(x / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-8)))


class PatchQuadratic(nn.Module):
    """Ablation: the 2-qubit amplitude-embedded filter computes exactly <Z_i> = x^T (U^T Z_i U) x for the normalised
    patch x (all gates are real). This classical filter computes x^T A_i x with free symmetric A_i - no circuit."""

    def __init__(self, n_out=2):
        super().__init__()
        self.A = nn.Parameter(0.5 * torch.randn(n_out, 4, 4))
        self.n_out = n_out

    def forward(self, x):
        x = x / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-8)
        A = 0.5 * (self.A + self.A.transpose(1, 2))
        return torch.einsum("bi,oij,bj->bo", x, A, x)


class HybridQCNN(nn.Module):
    """2x2 stride-2 quanvolution (shared trainable PQC) -> Conv(K/2->F) -> ReLU -> BN -> FC -> sigmoid.
    embed='amplitude' (Q=2 qubits) or 'angle' (Q=4 qubits).  filt='classical' = ablation."""

    def __init__(self, K, Nt, F=8, m=3, L=2, embed="amplitude", filt="quantum"):
        super().__init__()
        assert K % 2 == 0
        if filt == "quantum":
            self.filt = PQC(2 if embed == "amplitude" else 4, L, embed)
            nq = self.filt.Q
        else:
            self.filt = PatchQuadratic(2) if filt == "quadratic" else PatchClassical(2)
            nq = 2
        self.K, self.Nt, self.nq, self.embed, self.kind = K, Nt, nq, embed, filt
        self.feat = ConvFeat(K // 2, F, m)
        self.fc = nn.Linear(F * Nt * (nq - m + 3), 2 * K)

    def forward(self, x):  # x (B,K,2Nt)
        B, K, Nt = x.shape[0], self.K, self.Nt
        patches = x.reshape(B, K // 2, 2, Nt, 2).permute(0, 1, 3, 2, 4).reshape(-1, 4)
        if self.kind == "quantum" and self.embed == "angle":
            patches = torch.tanh(patches) * math.pi / 2
        y = self.filt(patches).reshape(B, K // 2, Nt, self.nq)
        return torch.sigmoid(self.fc(self.feat(y)))


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------- analytic parameter counts (Sec. III-C)
def p_cnn(K, Nt, F=8, m=3):
    return (K * m * m + 3) * F + 2 * K * (F * (2 * Nt - m + 3) * (4 - m) + 1)


def p_qnn(K, Nt, F=8, m=3, Q=4, L=2):
    return (K * m * m + 3) * F + (F * (2 * Nt - m + 3) * (4 - m) + 1) * Q + L * Q + 2 * K * (Q + 1)


def p_qnn_t(K, Nt, F=8, m=3, Q=4, L=2):
    return (F * (2 * Nt - m + 3) * (4 - m) + 1) * Q + L * Q + 2 * K * (Q + 1)


def p_qcnn(K, Nt, F=8, m=3, Q=2, L=2, FQ=2):
    return L * Q + (K // FQ * m * m + 3) * F + 2 * K * (F * (2 * Nt // FQ - m + 3) * (Q - m + 3) + 1)
