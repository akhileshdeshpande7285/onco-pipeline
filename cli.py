"""Command line interface:  python -m oncopipe <command>"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import tools
from .core import Ledger, get_key, load_config


def _base(cfg_path: str) -> Path:
    return Path(cfg_path).resolve().parent.parent


def cmd_run(a):
    from .pipeline import run_pipeline
    from .report import build_report

    base = _base(a.config)
    print(f"ONCOPIPE run  config={a.config}")
    res = run_pipeline(a.config, base)
    if not a.no_report:
        out = build_report(res, base)
        print(f"  report -> {out['pdf']}")
    s = res["summary"]
    print(f"  ledger {'INTACT' if s['ledger']['intact'] else 'BROKEN'} · {s['ledger']['entries']} entries · {s['total_seconds']}s total")


def cmd_stage(a):
    from .pipeline import run_pipeline

    cfg = load_config(a.config)
    base = _base(a.config)
    if a.stage != "ingest_qc":
        # dependencies are read from sealed artifacts of an earlier run
        print("(note: upstream artifacts are reloaded from the previous run's sealed artifacts)")
    run_pipeline(a.config, base, only=a.stage)


def cmd_report(a):
    from .report import build_report_from_run

    out = build_report_from_run(Path(a.from_run), _base(a.config))
    print("report ->", out["pdf"])


def cmd_list_tools(a):
    rows = tools.all_tools()
    for r in rows:
        if a.domain and a.domain.lower() not in r["domain"].lower():
            continue
        print(f"{r['domain']:<22}{r['name']:<30}{'auto' if r['detected'] else 'sim ':<5}{r['install']}")
    s = tools.summary()
    print(f"\n{s['n_tools']} tools / {s['n_domains']} domains · {s['n_detected']} detected on PATH · {s['n_fallback']} in-silico fallback")


def cmd_verify(a):
    cfg = load_config(a.config)
    base = _base(a.config)
    run_dir = base / cfg["out_dir"] / "runs" / (a.run or cfg["run_id"])
    ok, n, head = Ledger.verify_file(run_dir / "audit_ledger.jsonl", get_key(run_dir))
    print(("INTACT" if ok else "BROKEN: " + head), f"· {n} entries · head {head[:16]}")
    sys.exit(0 if ok else 1)


def cmd_selftest(a):
    from . import nn
    from .core import scan_phi

    ok, err = nn.grad_check()
    print(f"grad-check {'PASS' if ok else 'FAIL'} (max rel err {err:.2e})")
    assert nn.GCAMNet(0).n_params == 27034, "unexpected parameter count"
    assert not scan_phi("no identifiers here, TMB 2.8"), "scanner false positive"
    assert scan_phi("call 415-555-0142 or a@b.org")
    print("tool catalogue:", tools.summary()["n_tools"], "tools")
    print("selftest OK")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="oncopipe", description="End-to-end oncology multi-omics pipeline (RESEARCH USE ONLY)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("-c", "--config", default="config/pipeline.yaml"); p.add_argument("--no-report", action="store_true"); p.set_defaults(f=cmd_run)
    p = sub.add_parser("stage"); p.add_argument("stage"); p.add_argument("-c", "--config", default="config/pipeline.yaml"); p.add_argument("--run"); p.set_defaults(f=cmd_stage)
    p = sub.add_parser("report"); p.add_argument("--from", dest="from_run", required=True); p.add_argument("-c", "--config", default="config/pipeline.yaml"); p.set_defaults(f=cmd_report)
    p = sub.add_parser("list-tools"); p.add_argument("--domain"); p.set_defaults(f=cmd_list_tools)
    p = sub.add_parser("verify-ledger"); p.add_argument("--run"); p.add_argument("-c", "--config", default="config/pipeline.yaml"); p.set_defaults(f=cmd_verify)
    p = sub.add_parser("selftest"); p.set_defaults(f=cmd_selftest)
    a = ap.parse_args(argv)
    a.f(a)
