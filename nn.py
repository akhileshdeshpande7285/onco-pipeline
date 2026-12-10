"""GCAM-Net: gated cross-modal attention network (pure NumPy, manual backprop, Adam).

24 features -> 6 modality tokens (4 features each)
  shared Linear 4->16 + modality embedding + LayerNorm
  gated attention  s_i = tanh(h_i Wa + ba) . v ;  g = softmax(s) ;  c = sum_i g_i h_i
  fusion input = [c (16), mean_i h_i (16), raw features (24)] = 56
  MLP 56->128->96->64 (ReLU + dropout)
  heads: phenotype (8-class softmax), risk (binary sigmoid), response (regression)
Total parameters: 27,034.
"""
from __future__ import annotations

import numpy as np

MODALITIES = {
    "DNA": ["tmb", "msi", "hrd", "n_drivers"],
    "CNV": ["purity", "ploidy", "loh_fraction", "cnv_burden"],
    "STRUCTURAL": ["n_fusions", "sv_per_mb", "n_amp", "n_del"],
    "RNA": ["immune_score", "stromal_score", "proliferation", "rna_protein_r"],
    "EPIGENETIC": ["global_methylation", "mgmt_methylated", "cimp", "silenced_promoters"],
    "IMMUNO": ["malignant_fraction", "cd8_fraction", "n_neoepitopes", "strong_binders"],
}
FEATURES = [f for fs in MODALITIES.values() for f in fs]
PHENOTYPES = ["RTK", "Fusion", "HRD", "MSI", "CIMP", "Immune", "Mesenchymal", "Proliferative"]
PHENOTYPE_LABELS = ["RTK-driven", "Fusion-driven", "HRD-high", "MSI-high", "CIMP-high",
                    "Immune-inflamed", "Mesenchymal", "Proliferative"]
D, T, F_IN = 16, 6, 24
LOSS_W = {"phenotype": 1.0, "risk": 0.5, "response": 0.5}

# per-feature (mean, sd) of the healthy-ish reference cohort, and plausible hard bounds
FEATURE_STATS = {
    "tmb": (6.0, 4.0), "msi": (0.05, 0.08), "hrd": (0.25, 0.2), "n_drivers": (3.5, 1.8),
    "purity": (0.6, 0.15), "ploidy": (2.8, 0.7), "loh_fraction": (0.3, 0.15), "cnv_burden": (0.3, 0.15),
    "n_fusions": (1.0, 1.0), "sv_per_mb": (0.8, 0.5), "n_amp": (2.0, 1.5), "n_del": (2.0, 1.5),
    "immune_score": (0.5, 0.18), "stromal_score": (0.4, 0.18), "proliferation": (0.4, 0.18), "rna_protein_r": (0.5, 0.1),
    "global_methylation": (0.5, 0.08), "mgmt_methylated": (0.3, 0.45), "cimp": (0.15, 0.35), "silenced_promoters": (1.5, 1.4),
    "malignant_fraction": (0.45, 0.14), "cd8_fraction": (0.1, 0.06), "n_neoepitopes": (20, 12), "strong_binders": (6, 4),
}
# which features each phenotype pushes up (+) or down (-), in units of feature SD
PHENO_SHIFT = {
    "RTK": {"n_amp": 1.6, "n_drivers": 1.0, "proliferation": 0.5},
    "Fusion": {"n_fusions": 1.8, "sv_per_mb": 1.7, "n_drivers": -0.6},
    "HRD": {"hrd": 2.0, "loh_fraction": 1.4, "ploidy": 0.8, "cnv_burden": 1.0},
    "MSI": {"msi": 2.4, "tmb": 2.0, "n_neoepitopes": 1.6, "strong_binders": 1.4},
    "CIMP": {"cimp": 2.3, "global_methylation": 1.8, "silenced_promoters": 2.0},
    "Immune": {"immune_score": 1.8, "cd8_fraction": 2.0, "stromal_score": 0.4, "malignant_fraction": -1.0},
    "Mesenchymal": {"stromal_score": 2.0, "malignant_fraction": -1.4, "immune_score": 0.3, "purity": -1.0},
    "Proliferative": {"proliferation": 2.0, "tmb": 0.9, "purity": 0.8, "rna_protein_r": -0.5},
}
BINARY_FEATURES = {"mgmt_methylated", "cimp"}
NONNEG_INT = {"n_drivers", "n_fusions", "n_amp", "n_del", "n_neoepitopes", "strong_binders", "silenced_promoters"}


# --------------------------------------------------------------------------- synthetic cohort
def latent_risk(X: np.ndarray) -> np.ndarray:
    """Reference prognostic index in [0,1] from *raw* feature rows (also used by integration)."""
    idx = {f: i for i, f in enumerate(FEATURES)}
    z = lambda f: (X[..., idx[f]] - FEATURE_STATS[f][0]) / FEATURE_STATS[f][1]
    lin = (0.9 * z("proliferation") + 0.55 * z("hrd") + 0.45 * z("tmb") + 0.5 * z("sv_per_mb")
           + 0.35 * z("n_fusions") - 0.5 * z("cd8_fraction") - 0.35 * z("immune_score") + 0.25 * z("stromal_score")
           + 0.25 * z("loh_fraction"))
    return 1.0 / (1.0 + np.exp(-1.15 * lin))


def make_cohort(n: int, rng: np.random.Generator):
    """Synthetic multi-omic cohort with class-structured features, risk label and response."""
    probs = np.array([0.17, 0.12, 0.10, 0.09, 0.08, 0.13, 0.18, 0.13])
    y = rng.choice(8, size=n, p=probs / probs.sum())
    X = np.zeros((n, F_IN))
    for j, f in enumerate(FEATURES):
        mu, sd = FEATURE_STATS[f]
        X[:, j] = mu + sd * rng.normal(size=n)
    for i, c in enumerate(y):
        for f, shift in PHENO_SHIFT[PHENOTYPES[c]].items():
            j = FEATURES.index(f)
            X[i, j] += shift * FEATURE_STATS[f][1]
    for j, f in enumerate(FEATURES):
        if f in BINARY_FEATURES:
            X[:, j] = (X[:, j] > 0.5).astype(float)
        elif f in NONNEG_INT:
            X[:, j] = np.clip(np.round(X[:, j]), 0, None)
        elif f in ("purity", "loh_fraction", "cnv_burden", "msi", "hrd", "immune_score", "stromal_score",
                   "proliferation", "global_methylation", "malignant_fraction", "cd8_fraction"):
            X[:, j] = np.clip(X[:, j], 0.01, 0.99)
        elif f == "rna_protein_r":
            X[:, j] = np.clip(X[:, j], 0.05, 0.95)
        elif f == "ploidy":
            X[:, j] = np.clip(X[:, j], 1.5, 6.0)
        elif f == "tmb":
            X[:, j] = np.clip(X[:, j], 0.2, 60)
        elif f == "sv_per_mb":
            X[:, j] = np.clip(X[:, j], 0.0, None)
    r = latent_risk(X) + 0.045 * rng.normal(size=n)
    risk = (r > 0.5).astype(float)
    resp = np.clip(0.95 - 0.55 * (latent_risk(X) - 0.5) + 0.16 * rng.normal(size=n), 0.0, 1.6)
    return X, y, risk, resp


def split_indices(n: int, split: dict, rng: np.random.Generator):
    idx = rng.permutation(n)
    a, b = split["train"], split["train"] + split["val"]
    return idx[:a], idx[a:b], idx[b:b + split["test"]]


# --------------------------------------------------------------------------- model
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class GCAMNet:
    def __init__(self, seed: int = 0, dropout: float = 0.15):
        r = np.random.default_rng(seed)
        he = lambda i, o: r.normal(0, np.sqrt(2.0 / i), (i, o))
        xv = lambda i, o: r.normal(0, np.sqrt(1.0 / i), (i, o))
        self.p = {
            "W0": xv(4, D), "b0": np.zeros(D), "E": r.normal(0, 0.1, (T, D)),
            "gamma": np.ones(D), "beta": np.zeros(D),
            "Wa": xv(D, D), "ba": np.zeros(D), "v": r.normal(0, 0.3, D),
            "W1": he(56, 128), "b1": np.zeros(128), "W2": he(128, 96), "b2": np.zeros(96),
            "W3": he(96, 64), "b3": np.zeros(64),
            "Wp": xv(64, 8), "bp": np.zeros(8), "Wr": xv(64, 1), "br": np.zeros(1), "Wq": xv(64, 1), "bq": np.zeros(1),
        }
        self.dropout = dropout
        self.mu = np.zeros(F_IN)
        self.sd = np.ones(F_IN)
        self.rng = np.random.default_rng(seed + 1)

    @property
    def n_params(self) -> int:
        return int(sum(v.size for v in self.p.values()))

    # -- forward
    def forward(self, Xs: np.ndarray, train: bool = False, mask_rng=None):
        p, B = self.p, Xs.shape[0]
        tok = Xs.reshape(B, T, 4)
        Z = tok @ p["W0"] + p["b0"] + p["E"]
        mu = Z.mean(-1, keepdims=True)
        var = Z.var(-1, keepdims=True)
        inv = 1.0 / np.sqrt(var + 1e-5)
        xhat = (Z - mu) * inv
        H = p["gamma"] * xhat + p["beta"]
        A = np.tanh(H @ p["Wa"] + p["ba"])
        s = A @ p["v"]
        g = softmax(s)
        c = (g[..., None] * H).sum(1)
        m = H.mean(1)
        Fz = np.concatenate([c, m, Xs], axis=1)
        keep = 1.0 - self.dropout
        layers, masks = [], []
        h = Fz
        for W, b in (("W1", "b1"), ("W2", "b2"), ("W3", "b3")):
            a = h @ p[W] + p[b]
            rl = np.maximum(a, 0)
            if train and self.dropout > 0:
                mk = ((mask_rng or self.rng).random(rl.shape) < keep) / keep
            else:
                mk = np.ones_like(rl)
            layers.append((h, a))
            masks.append(mk)
            h = rl * mk
        logits = h @ p["Wp"] + p["bp"]
        risk_logit = (h @ p["Wr"] + p["br"])[:, 0]
        resp = (h @ p["Wq"] + p["bq"])[:, 0]
        cache = dict(tok=tok, xhat=xhat, inv=inv, H=H, A=A, g=g, Fz=Fz, layers=layers, masks=masks, h=h)
        return (logits, risk_logit, resp), cache

    # -- loss + backward
    def loss_and_grads(self, Xs, y, risk, resp, train=True, mask_rng=None):
        p, B = self.p, Xs.shape[0]
        (logits, rl, rp), c = self.forward(Xs, train=train, mask_rng=mask_rng)
        P = softmax(logits)
        ce = -np.log(P[np.arange(B), y] + 1e-12).mean()
        pr = 1 / (1 + np.exp(-rl))
        bce = -(risk * np.log(pr + 1e-12) + (1 - risk) * np.log(1 - pr + 1e-12)).mean()
        mse = ((rp - resp) ** 2).mean()
        loss = LOSS_W["phenotype"] * ce + LOSS_W["risk"] * bce + LOSS_W["response"] * mse

        G = {k: np.zeros_like(v) for k, v in p.items()}
        dP = P.copy()
        dP[np.arange(B), y] -= 1
        dP *= LOSS_W["phenotype"] / B
        dR = (LOSS_W["risk"] / B) * (pr - risk)
        dQ = (LOSS_W["response"] * 2.0 / B) * (rp - resp)
        h = c["h"]
        G["Wp"], G["bp"] = h.T @ dP, dP.sum(0)
        G["Wr"], G["br"] = h.T @ dR[:, None], dR.sum(keepdims=True)
        G["Wq"], G["bq"] = h.T @ dQ[:, None], dQ.sum(keepdims=True)
        dh = dP @ p["Wp"].T + dR[:, None] @ p["Wr"].T + dQ[:, None] @ p["Wq"].T
        for (W, b), (hin, a), mk in zip((("W3", "b3"), ("W2", "b2"), ("W1", "b1")), reversed(c["layers"]), reversed(c["masks"])):
            da = dh * mk * (a > 0)
            G[W], G[b] = hin.T @ da, da.sum(0)
            dh = da @ p[W].T
        dFz = dh
        dc, dm = dFz[:, :D], dFz[:, D:2 * D]
        H, g, A = c["H"], c["g"], c["A"]
        dH = g[..., None] * dc[:, None, :] + dm[:, None, :] / T
        dg = (H * dc[:, None, :]).sum(-1)
        ds = g * (dg - (g * dg).sum(1, keepdims=True))
        G["v"] = (ds[..., None] * A).sum((0, 1))
        dA = ds[..., None] * p["v"]
        dQa = dA * (1 - A ** 2)
        G["Wa"] = np.einsum("bti,btj->ij", H, dQa)
        G["ba"] = dQa.sum((0, 1))
        dH += dQa @ p["Wa"].T
        G["gamma"] = (dH * c["xhat"]).sum((0, 1))
        G["beta"] = dH.sum((0, 1))
        dxh = dH * p["gamma"]
        dZ = c["inv"] * (dxh - dxh.mean(-1, keepdims=True) - c["xhat"] * (dxh * c["xhat"]).mean(-1, keepdims=True))
        G["E"] = dZ.sum(0)
        G["b0"] = dZ.sum((0, 1))
        G["W0"] = c["tok"].reshape(-1, 4).T @ dZ.reshape(-1, D)
        return loss, G, dict(ce=ce, bce=bce, mse=mse)

    # -- convenience
    def standardise(self, X):
        return (X - self.mu) / self.sd

    def predict(self, X):
        (logits, rl, rp), c = self.forward(self.standardise(X), train=False)
        return softmax(logits), 1 / (1 + np.exp(-rl)), rp, c["g"]


def grad_check(seed: int = 3, n_checks: int = 24, eps: float = 1e-6) -> tuple[bool, float]:
    """Finite-difference check of every parameter tensor (dropout disabled)."""
    rng = np.random.default_rng(seed)
    net = GCAMNet(seed, dropout=0.0)
    X = rng.normal(size=(7, F_IN))
    y = rng.integers(0, 8, 7)
    risk = rng.integers(0, 2, 7).astype(float)
    resp = rng.normal(size=7)
    _, G, _ = net.loss_and_grads(X, y, risk, resp, train=False)
    worst = 0.0
    for name, arr in net.p.items():
        flat = arr.reshape(-1)
        for i in rng.choice(flat.size, size=min(n_checks // 6 + 1, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + eps
            lp, _, _ = net.loss_and_grads(X, y, risk, resp, train=False)
            flat[i] = old - eps
            lm, _, _ = net.loss_and_grads(X, y, risk, resp, train=False)
            flat[i] = old
            num, ana = (lp - lm) / (2 * eps), G[name].reshape(-1)[i]
            worst = max(worst, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
    return worst < 1e-5, worst


# --------------------------------------------------------------------------- training
class Adam:
    def __init__(self, params, lr, wd=0.0, b1=0.9, b2=0.999):
        self.lr, self.wd, self.b1, self.b2, self.t = lr, wd, b1, b2, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k in params:
            g = grads[k] + (self.wd * params[k] if params[k].ndim > 1 else 0.0)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def evaluate(net: GCAMNet, X, y, risk, resp):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

    P, pr, rp, _ = net.predict(X)
    pred = P.argmax(1)
    fpr_r, tpr_r, _ = roc_curve(risk, pr)
    fpr_c, tpr_c, _ = roc_curve((y == 0).astype(int), P[:, 0])
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(8)), zero_division=0)),
        "risk_auroc": float(roc_auc_score(risk, pr)) if len(set(risk)) > 1 else float("nan"),
        "response_rmse": float(np.sqrt(((rp - resp) ** 2).mean())),
        "confusion": confusion_matrix(y, pred, labels=list(range(8))).tolist(),
        "roc_risk": [fpr_r.tolist(), tpr_r.tolist()],
        "roc_class0": [fpr_c.tolist(), tpr_c.tolist()],
    }


def train_model(cfg: dict, rng_seed: int, log=print):
    mc = cfg["model"]
    rng = np.random.default_rng(rng_seed)
    X, y, risk, resp = make_cohort(mc["cohort_size"], rng)
    tr, va, te = split_indices(len(X), mc["split"], rng)
    net = GCAMNet(rng_seed, mc["dropout"])
    net.mu, net.sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xs = net.standardise(X)
    opt = Adam(net.p, mc["lr"], mc["weight_decay"])
    hist = {"train": [], "val": [], "val_acc": []}
    best, best_p, bad = 1e9, None, 0
    for ep in range(mc["epochs"]):
        order = rng.permutation(tr)
        tl, nb = 0.0, 0
        for i in range(0, len(order), mc["batch_size"]):
            b = order[i:i + mc["batch_size"]]
            loss, G, _ = net.loss_and_grads(Xs[b], y[b], risk[b], resp[b], train=True)
            opt.step(net.p, G)
            tl += loss
            nb += 1
        vl, _, _ = net.loss_and_grads(Xs[va], y[va], risk[va], resp[va], train=False)
        P, _, _, _ = net.predict(X[va])
        hist["train"].append(tl / nb)
        hist["val"].append(float(vl))
        hist["val_acc"].append(float((P.argmax(1) == y[va]).mean()))
        if vl < best - 1e-4:
            best, best_p, bad = vl, {k: v.copy() for k, v in net.p.items()}, 0
        else:
            bad += 1
            if bad >= mc["patience"]:
                break
    if best_p:
        net.p = best_p
    metrics = evaluate(net, X[te], y[te], risk[te], resp[te])
    metrics.update(history=hist, epochs_run=len(hist["train"]), n_params=net.n_params, split=mc["split"],
                   cohort=mc["cohort_size"])
    return net, metrics, (X, y, risk, resp, tr, va, te)


def attribute(net: GCAMNet, x: np.ndarray, X_ref: np.ndarray, top: int = 4):
    """Ablation attribution: change in predicted-class probability when a feature is set to its cohort mean."""
    P0 = net.predict(x[None])[0][0]
    c = int(P0.argmax())
    mean = X_ref.mean(0)
    rows = []
    for j, f in enumerate(FEATURES):
        xa = x.copy()
        xa[j] = mean[j]
        rows.append((f, float(net.predict(xa[None])[0][0][c] - P0[c])))
    rows.sort(key=lambda r: -abs(r[1]))
    return rows[:top]


def save_weights(net: GCAMNet, path):
    np.savez(path, mu=net.mu, sd=net.sd, **net.p)
