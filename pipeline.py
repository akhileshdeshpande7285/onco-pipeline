"""Pipeline runner: executes the 12-stage DAG with a firewall crossing + sealed artifact per stage,
then trains / applies GCAM-Net and writes the run summary."""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import numpy as np

from . import nn, tools
from .core import (VERSION, DPSpec, Firewall, FirewallViolation, Ledger, RunContext, canonical, get_key, load_config,
                   seed_for, sha256)
from .knowledge import Knowledge
from .stages import STAGES, feature_vector


def make_context(cfg: dict, base: Path, resume: bool = False) -> RunContext:
    run_dir = base / cfg["out_dir"] / "runs" / cfg["run_id"]
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    key = get_key(run_dir)
    ledger = Ledger(run_dir / "audit_ledger.jsonl", key, resume=resume)
    seed = int(cfg["seed"])
    fw = Firewall(cfg, key, ledger, run_dir.parent.parent / "vault" / f"{cfg['run_id']}_reid_vault.json",
                  np.random.default_rng(seed_for(seed, "dp")))
    ctx = RunContext(cfg=cfg, run_dir=run_dir, key=key, ledger=ledger, firewall=fw, seed=seed)
    ctx.knowledge = Knowledge(cfg, base / cfg["out_dir"])
    return ctx


def _adapter(cfg: dict, base: Path, key: str):
    p = base / cfg.get("adapters_dir", "adapters") / f"{key}.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location(f"adapter_{key}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, "run", None)


def run_stage(ctx: RunContext, st: dict, base: Path, root_hash: str) -> dict:
    t0 = time.time()
    adapter = _adapter(ctx.cfg, base, st["key"])
    engine = f"adapter:{st['key']}" if adapter else "insilico"
    raw_payload, dp = (adapter or st["run"])(ctx)
    sealed = ctx.firewall.cross(st["key"], raw_payload, st["src"], st["dst"], dp, None)
    body = canonical(sealed)
    artifact_id = sha256(body)[:12]
    meta = {"stage": st["key"], "artifact_id": artifact_id, "parent": root_hash[:10], "engine": engine,
            "from": st["src"], "to": st["dst"], "k": sealed.get("_k", ctx.firewall.k_value),
            "dp_fields": (sealed.get("_dp") or {}).get("n", 0), "seconds": 0.0,
            "tools_on_path": [b for b in st["bins"] if tools.primary_detected([b])]}
    art = {"meta": meta, "payload": sealed, "sha256": sha256(body)}
    ctx.artifacts[st["key"]] = sealed
    ctx.ledger.append(kind="cross", stage=st["key"], src=st["src"], dst=st["dst"], artifact=artifact_id,
                      k=meta["k"], dp=meta["dp_fields"])
    ctx.ledger.append(kind="seal", stage=st["key"], artifact=artifact_id, sha256=art["sha256"])
    meta["seconds"] = round(time.time() - t0, 3)
    art["meta"] = meta
    (ctx.run_dir / "artifacts" / f"{st['key']}.json").write_text(json.dumps(art, indent=1, default=str))
    ctx.meta[st["key"]] = meta
    return meta


def run_pipeline(config_path: str | Path, base: Path | None = None, only: str | None = None, log=print) -> dict:
    cfg = load_config(config_path)
    base = Path(base or Path(config_path).resolve().parent.parent)
    ctx = make_context(cfg, base, resume=bool(only))
    if only and only != "ingest_qc":
        prev = json.load(open(ctx.run_dir / "run_summary.json"))
        ctx.firewall.k_value = prev["privacy"]["k_min"]
    root_hash = sha256(canonical({"run": cfg["run_id"], "seed": cfg["seed"], "v": VERSION}))
    stages = [s for s in STAGES if only in (None, s["key"])]
    t_all = time.time()
    for st in stages:
        meta = run_stage(ctx, st, base, root_hash)
        log(f"  [{st['n']:02d}] {st['key']:<12} {st['src'][:4]}->{st['dst'][:4]:<5} {meta['artifact_id']}  {meta['seconds']:.2f}s")
    if only:
        return {"ctx": ctx}
    ctx.firewall.write_vault()

    # ---- GCAM-Net: train on synthetic cohort, infer on this patient
    t0 = time.time()
    ok, worst = nn.grad_check()
    net, metrics, data = nn.train_model(cfg, seed_for(ctx.seed, "gcam"))
    x = feature_vector(ctx)
    P, pr, rp, g = net.predict(x[None])
    c = int(P[0].argmax())
    X_all = data[0]
    infer = {"phenotype": nn.PHENOTYPE_LABELS[c], "phenotype_short": nn.PHENOTYPES[c], "probability": float(P[0, c]),
             "class_probs": P[0].round(4).tolist(), "risk": float(pr[0]), "response": float(rp[0]),
             "attention": dict(zip(nn.MODALITIES, g[0].round(4).tolist())),
             "attribution": nn.attribute(net, x, X_all[data[4]]), "features": dict(zip(nn.FEATURES, x.round(5).tolist()))}
    model_out = {"metrics": {k: v for k, v in metrics.items()}, "inference": infer, "grad_check": {"pass": bool(ok), "max_rel_err": float(worst)},
                 "backend": "numpy (manual backprop, Adam)"}
    sealed = ctx.firewall.cross("model", model_out, "model", "report", None, ctx.firewall.k_value)
    aid = sha256(canonical(sealed))[:12]
    ctx.ledger.append(kind="cross", stage="model", src="model", dst="report", artifact=aid, k=ctx.firewall.k_value, dp=0)
    ctx.ledger.append(kind="seal", stage="model", artifact=aid, sha256=sha256(canonical(sealed)))
    nn.save_weights(net, ctx.run_dir / "model.npz")
    (ctx.run_dir / "artifacts" / "model.json").write_text(json.dumps({"meta": {"stage": "model", "artifact_id": aid}, "payload": sealed}, indent=1, default=str))
    ctx.artifacts["model"] = sealed
    ctx.meta["model"] = {"stage": "model", "artifact_id": aid, "seconds": round(time.time() - t0, 3)}
    log(f"  [NN] GCAM-Net  acc={metrics['accuracy']:.3f} f1={metrics['macro_f1']:.3f} auroc={metrics['risk_auroc']:.3f} params={net.n_params:,} gradcheck={'PASS' if ok else 'FAIL'}")

    ok_l, n_l, head = Ledger.verify_file(ctx.run_dir / "audit_ledger.jsonl", ctx.key)
    summary = {
        "run_id": cfg["run_id"], "version": VERSION, "total_seconds": round(time.time() - t_all, 2),
        "ledger": {"intact": ok_l, "entries": n_l, "head": head},
        "privacy": {"k_min": ctx.firewall.k_value, "epsilon": ctx.firewall.eps, "pseudonymised": ctx.firewall.pseudonymised,
                    "dp_fields": ctx.firewall.dp_fields, "quarantined": ctx.firewall.quarantined,
                    "phi_classes_blocked": sorted(ctx.firewall.blocked_classes)},
        "knowledge": {"log": ctx.knowledge.log, "counts": ctx.knowledge.counts()},
        "tools": tools.summary(), "stages": ctx.meta, "inference": infer,
        "metrics": {k: metrics[k] for k in ("accuracy", "macro_f1", "risk_auroc", "response_rmse", "n_params", "epochs_run")},
    }
    (ctx.run_dir / "run_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return {"ctx": ctx, "summary": summary, "metrics": metrics, "net": net, "model_out": model_out, "root": root_hash}
