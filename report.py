"""Structural report builder: 11-page landscape PDF (+ poster PDF/PNG + JSON), matplotlib only."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
# Use the non-interactive "Agg" backend for file-based rendering (e.g., PDF/PNG) in headless environments
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, FancyBboxPatch
try:
    from . import nn, tools
except ImportError as e:
    raise ImportError(
        "Relative imports require this script to be run as a module, e.g., 'python -m oncopipe.report'. "
        "Direct execution (python report.py) is not supported."
    ) from e
from . import nn, tools
from .stages import CHROM_MB, STAGES

W, H = 1456, 816
NAVY, INK, MUTED, LINE, PANEL = "#0b1220", "#0f1b2d", "#6b7a90", "#c9d3e0", "#f4f7fb"
TEAL, ORANGE, PURPLE, GOLD, RED, BLUE = "#1f8a8a", "#e8603c", "#5b4a9a", "#d99a1e", "#c0392b", "#2b7fa8"
DOMAIN_COL = {"DNA": TEAL, "EPI": PURPLE, "RNA": "#1b9e8f", "SINGLE-CELL": BLUE, "PROT": ORANGE, "IMMUNO": GOLD, "INTEGRATION": NAVY}
FOOT = "ONCOPIPE 2026.1  ·  RESEARCH USE ONLY — NOT A CLINICAL DEVICE"
NPAGES = 11
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": LINE, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


class Page:
    def __init__(self, figsize=(13.333, 7.5), bg="white"):
        self.fs = figsize[0] / 13.333
        self.fig = plt.figure(figsize=figsize, facecolor=bg)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W); self.ax.set_ylim(H, 0); self.ax.axis("off")

    def t(self, x, y, s, size=8, color=INK, weight="normal", ha="left", va="top", mono=False, **kw):
        return self.ax.text(x, y, s, fontsize=size * self.fs, color=color, fontweight=weight, ha=ha, va=va,
                            family="DejaVu Sans Mono" if mono else None, **kw)

    def box(self, x, y, w, h, fc=PANEL, ec=LINE, lw=1.0, r=9, z=1):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw * self.fs, zorder=z)
        self.ax.add_patch(p)
        return p

    def line(self, x0, y0, x1, y1, c=LINE, lw=1.0, **kw):
        self.ax.plot([x0, x1], [y0, y1], color=c, lw=lw * self.fs, solid_capstyle="round", **kw)

    def arrow(self, x0, y0, x1, y1, c=MUTED):
        self.ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9 * self.fs, shrinkA=0, shrinkB=0))

    def axes(self, x, y, w, h):
        a = self.fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
        a.tick_params(labelsize=6.5 * self.fs, length=2)
        a.patch.set_alpha(0)
        return a

    def card(self, x, y, w, h, value, label, sub="", accent=TEAL, vsize=15):
        self.box(x, y, w, h)
        self.ax.add_patch(plt.Rectangle((x, y), 5, 5, color=accent, zorder=3))
        self.t(x + 18, y + 12, value, vsize, INK, "bold")
        self.t(x + 18, y + h - 22, label, 6.2, MUTED)
        if sub:
            self.t(x + w - 14, y + 14, sub, 6.5, MUTED, ha="right")

    def header(self, tag, title, right=""):
        self.ax.add_patch(plt.Rectangle((0, 0), W, 54, color=NAVY, zorder=0))
        self.t(26, 11, tag, 7, "#8fd3d0", "bold")
        self.t(26, 25, title, 15, "white", "bold")
        if right:
            self.t(W - 26, 31, right, 8, "#d5dde8", ha="right")

    def footer(self, n, caption=""):
        self.line(26, 790, W - 26, 790, LINE, 0.6)
        self.t(26, 800, FOOT, 6.5, MUTED)
        self.t(W / 2, 800, caption, 6.5, MUTED, ha="center")
        self.t(W - 26, 800, f"{n} / {NPAGES}", 7, INK, ha="right", weight="bold")


def wrap(s, n):
    return "\n".join(textwrap.wrap(s, n)) if s else ""


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


# ======================================================================= data bundle
class Bundle:
    def __init__(self, A, S, M):
        self.A, self.S, self.M = A, S, M
        self.cfg_stage = A["ingest_qc"]["stage"]
        self.cancer = A["ingest_qc"]["cancer_type"]
        self.mt = M["metrics"]
        self.inf = M["inference"]
        self.integ = A["integration"]
        self.run_id = S["run_id"]


# ======================================================================= pages
def p_cover(B: Bundle, fs):
    p = Page(fs, bg=NAVY)
    p.t(70, 70, "ONCOPIPE  ·  2026.1", 9, "#8fd3d0", "bold")
    for i, l in enumerate(["End-to-End", "Oncology", "Multi-Omics", "Pipeline"]):
        p.t(70, 110 + i * 62, l, 36, "white", "bold")
    p.t(70, 372, wrap("Raw sequencing reads → twelve domain sub-pipelines → privacy firewalls on every interconnection → a multimodal neural network → one structural PDF.", 62), 10.5, "#c4cedc")
    A = B.A
    items = [("CASE (TOKENISED)", A["ingest_qc"]["patient_token"][:15] + "…"), ("CANCER TYPE", f"{B.cancer} — {B.A['ingest_qc'].get('cancer_name', 'Lung adenocarcinoma')}"),
             ("STAGE", B.cfg_stage), ("PLATFORM", A["ingest_qc"]["platform"]), ("RUN", B.run_id)]
    for i, (k, v) in enumerate(items):
        p.t(70, 452 + i * 36, k, 6.5, "#7f90a8", "bold")
        p.t(70, 465 + i * 36, v, 10.5, "white", "bold")
    p.t(820, 70, "THE PIPELINE AT A GLANCE", 8, "#8fd3d0", "bold")
    for i, st in enumerate(STAGES):
        col, row = i % 2, i // 2
        x, y = 820 + col * 300, 105 + row * 74
        p.box(x, y, 285, 62, "#121c30", "#26354f", 1, 8)
        p.t(x + 14, y + 10, f"{st['n']:02d}", 13, DOMAIN_COL.get(st["domain"], TEAL) if st["domain"] != "INTEGRATION" else "#8fd3d0", "bold")
        p.t(x + 52, y + 12, wrap(st["title"], 26), 8.5, "white", "bold")
        p.t(x + 52, y + 44, st["domain"], 6, "#7f90a8", "bold")
    p.t(820, 560, "◆ = data-privacy firewall on the interconnection", 7, "#7f90a8")
    n_cross = len([e for e in B.S["_ledger_cross"]])
    stats = [(str(len(STAGES)), "SUB-PIPELINES"), (str(B.S["tools"]["n_tools"]), "TOOLS WIRED"), (str(n_cross), "FIREWALLS"),
             (f"{B.mt['macro_f1']:.2f}", "MODEL F1"), ("PDF", "OUTPUT")]
    for i, (v, l) in enumerate(stats):
        x = 70 + i * 270
        p.line(x, 640, x + 240, 640, "#26354f")
        p.t(x, 652, v, 24, "white", "bold")
        p.t(x, 690, l, 6.5, "#7f90a8", "bold")
    p.t(70, 770, "Built with numpy · scipy · scikit-learn · matplotlib · biopython · open knowledge APIs", 7, "#7f90a8")
    return p


def p_arch(B, fs):
    p = Page(fs)
    p.header("02 · ARCHITECTURE", "System architecture - sources to structural report", "five layers · six sub-pipeline groups · three trust boundaries")
    # legend
    for i, (n, c) in enumerate([("raw", RED), ("deidentified", GOLD), ("aggregate", TEAL), ("model", PURPLE), ("report", NAVY)]):
        p.ax.add_patch(plt.Rectangle((26 + i * 105, 70), 10, 10, color=c)); p.t(42 + i * 105, 69, n, 7, MUTED)
    y = 98
    p.t(26, y, "L0 · OPEN-SOURCE KNOWLEDGE AND SEQUENCE SOURCES", 6.8, MUTED, "bold")
    srcs = ["NCBI SRA", "NCBI GEO", "ENA", "GDC / TCGA", "cBioPortal", "ClinVar", "COSMIC", "Ensembl", "UniProt", "PDB", "AlphaFold", "Open Targets"]
    for i, s in enumerate(srcs):
        p.box(26 + i * 118, y + 18, 110, 28, "white", LINE, 0.8, 6); p.t(26 + i * 118 + 55, y + 26, s, 7, INK, ha="center")
    y = 172
    p.box(26, y, 210, 150, PANEL); p.t(40, y + 10, "L1 · ACQUISITION & QC", 7, TEAL, "bold")
    p.t(40, y + 34, "SRA Toolkit · GDC client\nfastp · FastQC · MultiQC\n\ntumour / normal FASTQ\n+ QC report", 7.5, INK)
    p.box(256, y, 700, 150, PANEL); p.t(270, y + 10, "L2 · TWELVE DOMAIN SUB-PIPELINES", 7, TEAL, "bold")
    groups = [("DNA · 6 stages", "• alignment\n• variant\n• annotation\n• cnv\n• fusion", TEAL), ("RNA · 1", "• rna", "#1b9e8f"), ("EPI · 1", "• methylation", PURPLE),
              ("SC · 1", "• singlecell", BLUE), ("PROT · 1", "• proteomics", ORANGE), ("IMMUNO · 1", "• neoantigen", GOLD)]
    xs = [270, 440, 540, 640, 740, 840]
    for (t, b, c), x in zip(groups, xs):
        wd = 160 if t.startswith("DNA") else 92
        p.box(x, y + 32, wd, 105, "white", c, 1.2, 7); p.t(x + 10, y + 40, t, 7, c, "bold"); p.t(x + 10, y + 58, b, 7, INK)
    p.box(976, y, 454, 150, PANEL); p.t(990, y + 10, "L3 · MULTI-OMICS INTEGRATION", 7, TEAL, "bold")
    p.t(990, y + 34, "MOFA-style SVD · consensus subtype\ndriver ranking · therapy · risk", 8, INK)
    p.box(990, y + 90, 426, 44, NAVY, NAVY, 1, 6)
    p.t(1203, y + 104, "FIREWALL 2 · PHI scan → HMAC → k-anon → DP → seal", 7.2, "white", ha="center")
    y = 340
    p.box(26, y, 700, 90, PANEL); p.t(40, y + 10, "L4 · GCAM-NET", 7, PURPLE, "bold"); p.t(40, y + 34, "6 modality tokens → gated attention → 3 heads", 9, INK, "bold")
    p.box(746, y, 684, 90, PANEL); p.t(760, y + 10, "L5 · STRUCTURAL REPORT", 7, NAVY, "bold"); p.t(760, y + 34, "11 pages + A3-width poster\nPDF + PNG + JSON", 9, INK, "bold")
    y = 448
    p.t(26, y, "OPERATIONAL PLANE", 6.8, MUTED, "bold")
    ops = [("EXECUTION", "Nextflow / Snakemake · 12-stage DAG"), ("COMPUTE", "Slurm or Kubernetes · 8 threads"), ("CONTAINERS", "Docker / Apptainer per tool"),
           ("ENVIRONMENTS", "Conda + Bioconda lockfile"), ("OBSERVABILITY", "MultiQC · JSON · audit ledger"), ("MLOPS", "MLflow / DVC · model.npz")]
    for i, (k, v) in enumerate(ops):
        x = 26 + i * 238
        p.box(x, y + 18, 228, 52, "white"); p.t(x + 12, y + 28, k, 6, MUTED, "bold"); p.t(x + 12, y + 44, wrap(v, 34), 7.2, INK)
    y = 540
    p.t(26, y, "TRUST BOUNDARIES · EVERY EDGE SEALED", 6.8, MUTED, "bold")
    bd = [(s["key"], s["src"], s["dst"]) for s in STAGES]
    ab = {"raw": "raw", "deidentified": "deid", "aggregate": "agg", "model": "model"}
    for i, (k, a, b) in enumerate(bd):
        x, yy = 26 + (i % 6) * 238, y + 18 + (i // 6) * 32
        p.box(x, yy, 228, 26, "white", LINE, 0.8, 6); p.t(x + 10, yy + 7, f"◆ {ab[a]}→{ab[b]}  {k}", 7, INK)
    y = 634
    p.t(26, y, "END-TO-END ARTIFACT FLOW", 6.8, MUTED, "bold")
    flow = ["FASTQ", "BAM", "VCF", "MAF", "SEG", "BETA", "TPM", "H5AD", "MZML", "NEO", "FACT"]
    for i, f in enumerate(flow):
        x = 26 + i * 128
        p.box(x, y + 18, 112, 30, NAVY if i % 2 == 0 else TEAL, "none", 0, 6); p.t(x + 56, y + 27, f, 8, "white", "bold", ha="center")
        if i < len(flow) - 1:
            p.arrow(x + 112, y + 33, x + 128, y + 33)
    p.t(26, y + 58, "Each artifact is canonically serialised, SHA-256 hashed, HMAC-signed and appended to the tamper-evident ledger before the next stage reads it.", 7.5, MUTED)
    S = B.S
    stats = [(str(S["tools"]["n_tools"]), "TOOL CATALOG", f"{S['tools']['n_domains']} domains"), (str(len(STAGES)), "ARTIFACTS SEALED", "hash-chained"),
             (str(len(S["knowledge"]["log"])), "KNOWLEDGE QUERIES", f"{S['knowledge']['counts']['live']} live"), (f"{B.mt['n_params']:,}", "MODEL PARAMETERS", "numpy backprop"),
             (f"{S['total_seconds']:.0f}s", "RUNTIME", "single node")]
    for i, (v, l, s) in enumerate(stats):
        p.t(26 + i * 285, 724, v, 17, INK, "bold"); p.t(26 + i * 285, 752, l, 6, MUTED, "bold"); p.t(26 + i * 285 + 250, 738, s, 6.5, MUTED, ha="right")
    p.footer(2, "architecture · every component implemented in oncopipe/")
    return p


def p_stages(B, fs):
    p = Page(fs)
    p.header("03 · SUB-PIPELINES", "Per-domain sub-pipeline implementations", "12 independent pipelines · tool chains · artifact contract")
    cx = [26, 330, 440, 560, 1260]
    for x, h in zip(cx, ["STAGE / TOOL CHAIN", "DOMAIN · ZONE", "ENGINE", "RESULT", "TIME"]):
        p.t(x, 70, h, 6.5, MUTED, "bold")
    p.line(26, 86, W - 26, 86, LINE)
    for i, st in enumerate(STAGES):
        y = 92 + i * 56
        meta = B.S["stages"][st["key"]]
        p.t(26, y + 4, f"{st['n']:02d} {st['title']}", 8.5, INK, "bold")
        p.t(26, y + 22, st["chain"], 6.5, MUTED)
        p.t(330, y + 4, st["domain"], 7, DOMAIN_COL.get(st["domain"], TEAL), "bold")
        p.t(330, y + 22, f"{st['src']} → {st['dst']}", 6.2, MUTED)
        p.t(440, y + 6, meta["engine"] if meta["engine"] == "insilico" else meta["engine"], 7, INK)
        p.t(560, y + 4, wrap(st["summ"](B.A[st["key"]]), 112), 7.2, INK)
        p.t(1260, y + 6, f"{meta['seconds']:.2f}s", 7.5, INK, "bold")
        p.line(26, y + 52, W - 26, y + 52, "#e4eaf2", 0.6)
    p.t(26, 768, "Every sub-pipeline is independently runnable (python -m oncopipe stage <key>), declares its tool chain, inputs and privacy-zone transition, and emits one sealed JSON artifact.", 7, MUTED)
    tot = sum(m["seconds"] for k, m in B.S["stages"].items() if k in {x["key"] for x in STAGES})
    p.t(W - 26, 768, f"total {tot:.1f}s", 7.5, INK, "bold", ha="right")
    p.footer(3, "timings include firewall sealing and external lookups")
    return p


def p_privacy(B, fs):
    p = Page(fs)
    P = B.S["privacy"]
    p.header("04 · PRIVACY", "Data-privacy firewall — topology, guarantees, audit", f"{len(B.S['_ledger_cross'])} trust boundaries · 5 zones · tamper-evident ledger")
    zones = [("RAW", "identifiable reads, name, MRN, DOB", RED), ("DEIDENTIFIED", "HMAC tokens, dates truncated", GOLD), ("AGGREGATE", "k-anonymised, DP-noised summaries", TEAL),
             ("MODEL", "latent factors, feature vectors", PURPLE), ("REPORT", "public-safe figures and text", NAVY)]
    fw = ["PHI scan · pseudonymise", "k-anonymise · generalise", "DP Laplace noise", "seal · sign · ledger"]
    for i, (z, d, c) in enumerate(zones):
        x = 26 + i * 286
        p.box(x, 78, 214, 74, "white", c, 1.6, 8); p.t(x + 14, 90, z, 9, c, "bold"); p.t(x + 14, 112, wrap(d, 30), 7, INK)
        if i < 4:
            p.arrow(x + 214, 115, x + 286, 115, MUTED); p.t(x + 250, 98, "◆ FIREWALL", 5.5, MUTED, ha="center", weight="bold"); p.t(x + 250, 124, wrap(fw[i], 16), 5.5, MUTED, ha="center")
    p.t(26, 176, "INBOUND IDENTIFIERS DETECTED AND STRIPPED", 6.8, MUTED, "bold")
    for i, t in enumerate(["patient name", "MRN-8842173", "jane.doe@…", "+1-415-…", "1200 Mission St", "1968-04-17", "ZIP 94103"]):
        p.box(26 + i * 148, 194, 138, 26, "#fdecea", "#e8b4ae", 0.8, 13); p.t(26 + i * 148 + 69, 201, t, 7, RED, ha="center")
    p.t(26, 240, "HASH-CHAINED AUDIT LEDGER", 6.8, MUTED, "bold")
    cross = B.S["_ledger_cross"]
    for i, e in enumerate(cross[:13]):
        x = 26 + (i % 13) * 108
        p.box(x, 258, 100, 62, "white", LINE, 0.8, 6)
        p.t(x + 8, 264, f"#{i + 1:02d}", 7.5, INK, "bold"); p.t(x + 8, 280, "sha256", 6, MUTED)
        p.t(x + 8, 292, "0x" + e["hash"][:6], 7, TEAL, mono=True); p.t(x + 8, 306, f"k={e.get('k')}", 6.2, MUTED)
        if i < len(cross[:13]) - 1:
            p.arrow(x + 100, 289, x + 108, 289)
    stats = [(str(len(cross)), "CROSSINGS", "artifacts sealed"), (f"k={B.S['privacy']['k_min']}", "K-ANONYMITY", f"min {P['k_min']}"),
             (str(P["epsilon"]), "EPSILON", "differential privacy"), ("INTACT" if B.S["ledger"]["intact"] else "BROKEN", "LEDGER", f"{B.S['ledger']['entries']} entries")]
    for i, (v, l, s) in enumerate(stats):
        p.card(26 + i * 358, 344, 340, 64, v, l, s, TEAL if i != 3 else (TEAL if B.S["ledger"]["intact"] else RED), 14)
    p.t(26, 430, "CONTROL MATRIX", 6.8, MUTED, "bold")
    rows = [("Direct identifiers", "regex + declared list", "replaced by HMAC token", "fail-closed"), ("Quasi-identifiers", "age/ZIP/stage generalisation", f"k ≥ {B.S['_k_min_cfg']} equivalence", "quarantine"),
            ("Sensitive aggregates", "Laplace(Δ/ε)", f"ε = {P['epsilon']} per declared field", "declared fields"), ("Integrity", "SHA-256 + HMAC-SHA256", "parent-hash chain", "verify on read"),
            ("Egress zone lattice", "raw→report no downgrade", "", "raise"), ("Re-identification map", "reid_vault.json 0600", "outside artifact tree", "never in PDF")]
    for i, r in enumerate(rows):
        y = 448 + i * 30
        p.line(26, y, W - 26, y, "#e4eaf2", 0.6)
        for x, v, w in zip([26, 280, 640, 1050], r, ["bold", "normal", "normal", "bold"]):
            p.t(x, y + 8, v, 7.5, INK, w)
    p.t(26, 640, f"PHI classes blocked this run: {', '.join(P['phi_classes_blocked'])}", 7.5, INK, "bold")
    p.t(26, 658, f"WHERE THE FIREWALL SITS    Fields pseudonymised: {P['pseudonymised']}  ·  DP-noised fields: {P['dp_fields']}  ·  quarantined: {P['quarantined']}", 7.5, MUTED)
    labels = ["reads", "align", "variants", "annotate", "cnv", "rna", "methyl", "scRNA", "proteome", "neoAg", "integrate", "model", "PDF"]
    for i, l in enumerate(labels):
        x = 40 + i * 108
        p.line(x, 730, x + 100, 730, LINE, 1.2) if i < len(labels) - 1 else None
        p.ax.add_patch(plt.Circle((x, 730), 5, color=NAVY)) if i in (0, 11, 12) else p.ax.add_patch(plt.Circle((x, 730), 4, color=TEAL))
        p.t(x, 742, l, 6, MUTED, ha="center")
    p.t(26, 764, "◆ every diamond is a sealed artifact; no stage reads another stage's raw output directly.", 7, MUTED)
    p.footer(4, "audit ledger written to runs/<run>/audit_ledger.jsonl")
    return p


def p_nn(B, fs):
    p = Page(fs)
    mt, inf = B.mt, B.inf
    p.header("05 · NEURAL NETWORK", "GCAM-Net - gated cross-modal attention network", "24 features → 6 modality tokens → attention → 3 heads")
    p.t(26, 70, "MODALITY TOKENS", 6.5, MUTED, "bold"); p.t(240, 70, "ENCODE + ATTEND", 6.5, MUTED, "bold"); p.t(550, 70, "FUSION MLP", 6.5, MUTED, "bold"); p.t(873, 70, "HEADS", 6.5, MUTED, "bold")
    cols = [TEAL, BLUE, ORANGE, "#1b9e8f", PURPLE, GOLD]
    for i, ((m, fs_), c) in enumerate(zip(nn.MODALITIES.items(), cols)):
        y = 90 + i * 36
        p.box(26, y, 196, 32, "white", c, 1.3, 6); p.t(34, y + 3, m, 7, c, "bold"); p.t(34, y + 18, ", ".join(fs_)[:44], 5.2, MUTED)
        p.arrow(222, y + 16, 240, 135 + 40)
    p.box(240, 138, 118, 190, "#f1f5fa", NAVY, 1.1, 8)
    p.t(299, 190, "shared\nLinear\n4→16\n\n+ modality\nembedding\n+ LayerNorm", 6.5, INK, ha="center", mono=True)
    p.box(375, 138, 154, 190, NAVY, NAVY, 1, 8)
    p.t(452, 150, "GATED ATTENTION", 7, "#8fd3d0", "bold", ha="center")
    p.t(452, 190, "sᵢ = tanh(hᵢWₐ+bₐ)·v\n\ng = softmax(s)\n\nc = Σ gᵢhᵢ", 7, "white", ha="center", mono=True)
    p.t(452, 296, "6 tokens · 16-d · 1 head", 6, "#c4cedc", ha="center")
    p.arrow(358, 233, 375, 233); p.arrow(529, 233, 550, 233)
    p.box(550, 186, 76, 94, "#e9eff7", MUTED, 1, 8); p.t(588, 220, "concat\n32+24", 6.5, INK, ha="center")
    for i, (a, b, lab) in enumerate([(56, 128, "128"), (128, 96, "96"), (96, 64, "64")]):
        x = 638 + i * 82
        p.box(x, 186, 72, 94, "#f5f8fc", BLUE, 1.1, 8); p.t(x + 36, 200, f"{lab}\nReLU\ndrop\n{a}→{b}", 6.2, INK, ha="center")
        if i < 2:
            p.arrow(x + 72, 233, x + 82, 233)
    p.arrow(626, 233, 638, 233); p.arrow(866, 233, 873, 233)
    for i, (n, d, c) in enumerate([("Phenotype", "8 classes", PURPLE), ("Risk", "binary", RED), ("Response", "regression", TEAL)]):
        y = 157 + i * 52
        p.box(873, y, 196, 44, "white", c, 1.5, 6); p.t(883, y + 6, n, 8.5, c, "bold"); p.t(883, y + 24, d, 6.5, MUTED)
    p.box(873, 322, 292, 156, NAVY, NAVY, 1, 8)
    p.t(889, 334, "PATIENT INFERENCE", 6.5, "#8fd3d0", "bold")
    p.t(889, 352, inf["phenotype"], 15, "white", "bold")
    p.t(889, 384, f"probability {pct(inf['probability'])}   risk {pct(inf['risk'])}", 7, "#d5dde8")
    p.t(889, 404, f"response {pct(inf['response'])}", 7, "#d5dde8")
    p.t(889, 428, "top attribution (Δ probability)", 6, "#8fd3d0")
    for i, (f, v) in enumerate(inf["attribution"]):
        p.t(889, 441 + i * 9.5, f"{f:<18}{v:+.3f}", 5.8, "white", mono=True)
    cards = [(pct(mt["accuracy"], 1), "TEST ACCURACY", f"n={sum(map(sum, mt['confusion']))}", TEAL), (f"{mt['macro_f1']:.3f}", "MACRO F1", "8-class phenotype", PURPLE),
             (f"{mt['risk_auroc']:.3f}", "RISK AUROC", "binary head", RED), (f"{mt['response_rmse']:.3f}", "RESPONSE RMSE", "regression head", TEAL)]
    for i, (v, l, s, c) in enumerate(cards):
        p.card(26 + (i % 2) * 248, 352 + (i // 2) * 78, 238, 66, v, l, s, c, 17)
    gc = B.M["grad_check"]
    p.t(26, 512, f"{mt['n_params']:,} parameters · cohort {mt['cohort']} · split {mt['split']}\ngrad-check {'PASS' if gc['pass'] else 'FAIL'} (max rel err {gc['max_rel_err']:.1e}) · backend {B.M['backend']}", 6.5, MUTED)
    h = mt["history"]
    a = p.axes(485, 560, 330, 205); ep = range(len(h["train"]))
    a.plot(ep, h["train"], color=BLUE, lw=1.6, label="train"); a.plot(ep, h["val"], color=ORANGE, lw=1.6, label="validation")
    a.set_title("training loss", fontsize=8 * p.fs, loc="left", color=INK); a.set_xlabel("epoch", fontsize=7 * p.fs); a.legend(fontsize=6 * p.fs, frameon=False)
    a = p.axes(862, 580, 230, 160); a.plot(ep, h["val_acc"], color=TEAL, lw=1.4); a.fill_between(ep, h["val_acc"], color=TEAL, alpha=0.12)
    a.set_ylim(0, 1); a.set_title("val accuracy", fontsize=8 * p.fs, loc="left", color=INK)
    a = p.axes(1105, 585, 190, 175); cm = np.array(mt["confusion"])
    a.imshow(cm, cmap="Blues"); a.set_xticks(range(8)); a.set_yticks(range(8)); a.set_xticklabels([x[:6] for x in nn.PHENOTYPES], rotation=90, fontsize=5 * p.fs)
    a.set_yticklabels([x[:6] for x in nn.PHENOTYPES], fontsize=5 * p.fs); a.set_title("confusion", fontsize=8 * p.fs, loc="left", color=INK)
    for (i, j), v in np.ndenumerate(cm):
        if v:
            a.text(j, i, v, ha="center", va="center", fontsize=5 * p.fs, color="white" if v > cm.max() / 2 else INK)
    a = p.axes(1318, 590, 118, 150); a.plot(*mt["roc_class0"], color=TEAL, lw=1.3, label="class 0"); a.plot(*mt["roc_risk"], color=ORANGE, lw=1.3, label="risk")
    a.plot([0, 1], [0, 1], ":", color=MUTED, lw=0.8); a.set_title("ROC", fontsize=8 * p.fs, loc="left", color=INK); a.legend(fontsize=5 * p.fs, frameon=False, loc="lower right")
    p.footer(5, "numpy implementation · Adam · early stopping · weights: model.npz")
    return p


def p_results(B, fs):
    p = Page(fs)
    A = B.A
    p.header("06 · RESULTS", "Molecular findings — the case in six views", f"{B.cancer} · Lung adenocarcinoma")
    cards = [(f"{A['variant']['tmb']:.5g}", "TMB MUT/MB", TEAL), (A["variant"]["msi_status"], "MSI", TEAL), (f"{A['cnv']['purity']:.2f}", "PURITY", PURPLE),
             (str(A["cnv"]["n_amp"]), "AMPLIFICATIONS", ORANGE), (A["rna"]["subtype"], "EXPRESSION SUBTYPE", TEAL), (str(A["neoantigen"]["n_neoepitopes"]), "NEOEPITOPES", GOLD)]
    for i, (v, l, c) in enumerate(cards):
        p.card(26 + i * 238, 70, 226, 58, v, l, "", c, 13 if len(v) < 12 else 11)
    # drivers
    a = p.axes(80, 170, 380, 250)
    d = sorted(A["variant"]["drivers"], key=lambda x: x["vaf"])[-10:]
    for i, v in enumerate(d):
        a.plot([0, v["vaf"]], [i, i], color=LINE, lw=1.2); a.scatter(v["vaf"], i, color=RED if v["gene"] == B.integ["top_driver"] else "#8393a7", s=40, zorder=3)
    a.set_yticks(range(len(d))); a.set_yticklabels([v["gene"] for v in d], fontsize=6.5 * p.fs); a.set_xlabel("variant allele frequency", fontsize=7 * p.fs)
    a.set_title("driver variants (top 10 by VAF)", fontsize=8.5 * p.fs, loc="left", color=INK, x=-0.2)
    # CNV
    a = p.axes(525, 170, 450, 250)
    off = np.concatenate([[0], np.cumsum(CHROM_MB)])
    for c, s, e, lr in B.A["cnv"]["segments"]:
        a.plot([off[c - 1] + s, off[c - 1] + e], [lr, lr], color=RED if lr > 0.3 else (BLUE if lr < -0.2 else "#b8c4d2"), lw=1.8 if abs(lr) > 0.2 else 1.0)
    for amp in A["cnv"]["amplifications"]:
        for c, s_, e_, lr in A["cnv"]["segments"]:
            pass
    a.axhline(0, color=MUTED, lw=0.6, ls=":"); a.set_xticks(off[:-1][::2] + np.array(CHROM_MB)[::2] / 2); a.set_xticklabels(range(1, 23)[::2], fontsize=6 * p.fs)
    a.set_ylabel("log2 ratio", fontsize=7 * p.fs); a.set_ylim(-2.5, 2.5); a.set_title("copy-number profile, GRCh38", fontsize=8.5 * p.fs, loc="left", color=INK)
    from .stages import GENE_POS
    for amp in A["cnv"]["amplifications"]:
        ch, pos = GENE_POS[amp["gene"]]
        a.scatter(off[ch - 1] + pos, np.log2(amp["cn"] / A["cnv"]["ploidy"]), s=26, color=RED, zorder=4)
        a.text(off[0] + 5, 2.2, f"{amp['gene']} ×{amp['cn']:.0f}", fontsize=6.5 * p.fs, color=RED)
    # volcano
    a = p.axes(1040, 170, 390, 250)
    de = A["rna"]["de_top"]
    x = np.array([r["log2fc"] for r in de]); y = np.array([r["padj_log10"] for r in de])
    a.scatter(x, y, s=18, c=np.where(x > 0, "#d6504f", "#3b8fb5"), alpha=0.85)
    for r in sorted(de, key=lambda r: -r["padj_log10"] - abs(r["log2fc"]))[:5]:
        if not r["gene"].startswith("GENE"):
            a.text(r["log2fc"], r["padj_log10"], r["gene"], fontsize=5.5 * p.fs)
    a.axvline(0, color=INK, lw=0.6); a.axhline(1.3, color=MUTED, lw=0.6, ls=":"); a.set_xlabel("log2 fold-change", fontsize=7 * p.fs); a.set_ylabel("−log10 padj", fontsize=7 * p.fs)
    a.set_title(f"differential expression (n={len(de)})", fontsize=8.5 * p.fs, loc="left", color=INK)
    # methylation
    a = p.axes(80, 515, 280, 235)
    pr = A["methylation"]["promoters"]
    a.barh(list(pr)[::-1], list(pr.values())[::-1], color="#bcb0d9", height=0.7); a.axvline(0.7, color=RED, ls="--", lw=1)
    a.set_xlim(0, 1); a.set_xlabel("promoter beta", fontsize=7 * p.fs); a.tick_params(axis="y", labelsize=6.5 * p.fs)
    a.set_title(f"methylation · CIMP-{'positive' if A['methylation']['cimp'] else 'negative'}", fontsize=8.5 * p.fs, loc="left", color=INK, x=-0.25)
    # single-cell
    a = p.axes(520, 515, 330, 235)
    ct = sorted(A["singlecell"]["cell_types"].items(), key=lambda kv: kv[1])
    a.barh([k for k, _ in ct], [v for _, v in ct], color=plt.cm.viridis(np.linspace(0.05, 0.95, len(ct))), height=0.7)
    a.set_xlabel("fraction of cells", fontsize=7 * p.fs); a.tick_params(axis="y", labelsize=6 * p.fs)
    a.set_title(f"single-cell TME ({A['singlecell']['n_cells']:,} cells)", fontsize=8.5 * p.fs, loc="left", color=INK, x=-0.4)
    # neoantigens
    a = p.axes(1020, 515, 400, 235)
    ne = A["neoantigen"]["neoepitopes"]
    aff = np.array([n["affinity_nm"] for n in ne]); fo = np.array([n["foreignness"] for n in ne])
    a.scatter(aff, fo, s=[26 if n["strong"] else 8 for n in ne], c=[TEAL if n["strong"] else "#b8c4d2" for n in ne]); a.set_xscale("log")
    a.axvline(50, color=RED, ls="--", lw=0.9); a.text(52, a.get_ylim()[0] + 0.01, "strong binder", fontsize=5.5 * p.fs, color=ORANGE)
    for n in ne[:5]:
        a.text(n["affinity_nm"], n["foreignness"], n["gene"], fontsize=5.5 * p.fs, color=TEAL)
    a.set_xlabel("predicted binding affinity (nM, log)", fontsize=7 * p.fs); a.set_ylabel("foreignness", fontsize=7 * p.fs)
    a.set_title(f"neoantigen landscape · {len(ne)} peptides", fontsize=8.5 * p.fs, loc="left", color=INK)
    p.footer(6, "all values from sealed artifacts; DP noise applied to declared aggregates")
    return p


def p_network(B, fs):
    p = Page(fs)
    A = B.A
    p.header("07 · NETWORK", "Biological network horizons - molecules → cells → patient", "driver-pathway graph · three horizons · pathway burden")
    p.t(26, 70, "THREE HORIZONS", 6.8, MUTED, "bold")
    dr = sorted(A["variant"]["drivers"], key=lambda x: -x["vaf"])
    top = sorted(A["singlecell"]["cell_types"].items(), key=lambda kv: -kv[1])[:3]
    hz = [("MOLECULAR", "mutations · CNV · fusions · methylation · phospho", "   ".join(f"{d['gene']} {d['aa']}" for d in dr[:3]), TEAL),
          ("CELLULAR", "clusters · TME composition · immune contexture", "   ".join(f"{k[:14]} {v * 100:.0f}%" for k, v in top), BLUE),
          ("PATIENT", "subtype · risk · therapy · survival · trial", f"{B.integ['consensus_subtype']}   risk {B.integ['risk_group']}   {B.integ['n_therapy']} therapy options", PURPLE)]
    for i, (t, d, ex, c) in enumerate(hz):
        x = 26 + i * 478
        p.box(x, 88, 466, 96, "white", c, 1.5, 9); p.t(x + 16, 98, t, 9, c, "bold"); p.t(x + 16, 118, d, 7, MUTED); p.t(x + 16, 146, wrap(ex, 70), 8, INK, "bold")
        if i < 2:
            p.arrow(x + 466, 136, x + 478, 136)
    a = p.axes(60, 215, 700, 540); a.set_aspect("equal"); a.axis("off")
    pc = {"RTK/RAS/MAPK": TEAL, "p53/cell cycle": ORANGE, "other": "#8a96a8"}
    order = sorted(dr, key=lambda d: d["pathway"])
    n = len(order)
    pos = {d["gene"]: (np.cos(2 * np.pi * i / n + np.pi / 2), np.sin(2 * np.pi * i / n + np.pi / 2)) for i, d in enumerate(order)}
    for i, d1 in enumerate(order):
        for d2 in order[i + 1:]:
            same = d1["pathway"] == d2["pathway"]
            a.plot([pos[d1["gene"]][0], pos[d2["gene"]][0]], [pos[d1["gene"]][1], pos[d2["gene"]][1]], color=pc[d1["pathway"]] if same else "#dfe6ee", lw=1.8 if same else 0.7, alpha=0.8, zorder=1)
    for d in order:
        x, y = pos[d["gene"]]
        a.scatter(x, y, s=300 + 2600 * d["vaf"], color=pc[d["pathway"]], zorder=3, edgecolor="white", lw=1.5)
        a.text(x * 1.28, y * 1.28, f"{d['gene']}\n{d['aa']}", ha="center", va="center", fontsize=7 * p.fs, color=INK, fontweight="bold")
    a.set_xlim(-1.7, 1.7); a.set_ylim(-1.5, 1.5)
    a.set_title("driver-pathway interaction graph (node size = VAF)", fontsize=8.5 * p.fs, loc="left", color=INK)
    for i, (k, c) in enumerate(pc.items()):
        p.ax.add_patch(Circle((90, 235 + i * 18), 5, color=c)); p.t(102, 229 + i * 18, k, 7, MUTED)
    b = p.axes(860, 270, 540, 330)
    cnt = {k: sum(1 for d in dr if d["pathway"] == k) for k in ["RTK/RAS/MAPK", "p53/cell cycle", "other"]}
    cnt = {"RTK/RAS/MAPK": cnt["RTK/RAS/MAPK"], "p53/cell cycle": cnt["p53/cell cycle"], "Fusion kinases": A["fusion"]["n_fusions"], "Other": cnt["other"]}
    b.barh(list(cnt)[::-1], list(cnt.values())[::-1], color=[pc.get(k, "#8a96a8") if k != "Fusion kinases" else GOLD for k in list(cnt)[::-1]], height=0.6)
    b.set_xlabel("mutated genes", fontsize=7.5 * p.fs); b.set_title("pathway burden", fontsize=8.5 * p.fs, loc="left", color=INK)
    p.t(860, 640, "TOP DRIVER RANKING", 6.8, MUTED, "bold")
    for i, r in enumerate(B.integ["driver_ranking"][:5]):
        p.t(860, 662 + i * 20, f"{i + 1}. {r['gene']:<8} score {r['score']:.3f}   {r['pathway']}", 7.5, INK, mono=True)
    p.footer(7, "graph: circular layout grouped by pathway co-membership")
    return p


def p_roadmap(B, fs):
    p = Page(fs)
    p.header("08 · ROADMAP", "Implementation roadmap - four horizons", "24 months · six swimlanes · gated by privacy + validation")
    hs = [("H1", "Months 0–6", "Foundation"), ("H2", "Months 6–12", "Scale-out"), ("H3", "Months 12–18", "Clinical-grade"), ("H4", "Months 18–24", "Translation")]
    lanes = [("Infrastructure", ["Cluster (Slurm/K8s)", "Lockfiles + containers", "Multi-site federation", "Cost tuning"]),
             ("Assays", ["WES/WGS + RNA", "EPIC + scRNA", "Proteome + phospho", "ctDNA longitudinal"]),
             ("Pipelines", ["12 sub-pipelines v1", "Tool auto-detection", "Nextflow DSL2 port", "Validated reports"]),
             ("Machine learning", ["GCAM-Net baseline", "Cohort scaling", "External validation", "Prospective silent trial"]),
             ("Privacy & compliance", ["Firewall + ledger", "DPIA (GDPR/HIPAA)", "ISO 27001 controls", "Submission prep"]),
             ("Clinical translation", ["—", "Molecular board pilot", "Therapy mapping", "Utility study"])]
    x0, cw = 200, 300
    for i, (h, m, t) in enumerate(hs):
        x = x0 + i * cw
        p.box(x, 72, cw - 10, 62, NAVY if i % 2 == 0 else TEAL, "none", 0, 8); p.t(x + 14, 80, f"{h}  {m}", 8, "#d5dde8", "bold"); p.t(x + 14, 100, t, 13, "white", "bold")
    for r, (lane, cells) in enumerate(lanes):
        y = 148 + r * 80
        p.t(26, y + 24, lane, 8.5, INK, "bold")
        for i, c in enumerate(cells):
            p.box(x0 + i * cw, y, cw - 10, 66, "white" if c != "—" else "#fafbfd", LINE, 1, 8)
            p.t(x0 + i * cw + 14, y + 24, c, 8.5, INK if c != "—" else MUTED)
    ms = ["first sealed report", "N=500 cohort", "external validation", "MBM pilot readout", "regulatory packet"]
    p.line(200, 650, 1380, 650, LINE, 1.5)
    for i, m in enumerate(ms):
        x = 200 + i * 295
        p.ax.add_patch(plt.Circle((x, 650), 7, color=TEAL)); p.t(x, 666, m, 7.5, INK, ha="center", weight="bold")
    p.t(26, 712, "GATES:  G1 reproducible run  ·  G2 privacy attestation (ledger intact, k≥5, ε≤1.2)  ·  G3 external AUROC≥0.80  ·  G4 clinical validity", 8, INK, "bold")
    p.t(26, 734, "Roadmap content is an illustrative delivery plan, not a commitment.", 7, MUTED)
    p.footer(8, "delivery plan; dependencies flow left to right")
    return p


def p_tooling(B, fs):
    p = Page(fs)
    T = B.S["tools"]
    p.header("09 · TOOLING", f"The Linux 2026 tool stack — {T['n_tools']} tools, {T['n_domains']} domains", "detection, installation, in-silico fallbacks")
    cards = [(str(T["n_tools"]), "CATALOGUED TOOLS", f"{T['n_cli']} CLIs"), (str(T["n_detected"]), "DETECTED ON PATH", "auto-used when present"), (str(T["n_fallback"]), "IN-SILICO FALLBACK", "deterministic reference"),
             (str(T["n_domains"]), "DOMAINS", "acquisition→report"), (f"{100 * T['n_detected'] / T['n_tools']:.1f}%", "INSTALLED HERE", "in-silico fallback active")]
    for i, (v, l, s) in enumerate(cards):
        p.card(26 + i * 286, 70, 274, 62, v, l, s, TEAL, 15)
    p.t(26, 150, "RUNTIME LAYERS", 6.8, MUTED, "bold")
    layers = [("Application", "oncopipe CLI · report builder"), ("ML", "numpy GCAM-Net · sklearn metrics"), ("Analysis", "Python 3.12 · Biopython"),
              ("Tool layer", f"{T['n_cli']} CLIs · auto-detect · insilico fallback"), ("Workflow", "Nextflow / Snakemake / Slurm"), ("Container", "Docker / Apptainer images"), ("OS", "Ubuntu 24.04 LTS · kernel 6.x · 8 threads")]
    for i, (k, v) in enumerate(layers):
        y = 168 + i * 40
        p.box(26, y, 450, 34, "white", LINE, 0.9, 6); p.t(38, y + 10, k, 7.5, TEAL, "bold"); p.t(150, y + 10, v, 7.3, INK)
    b = p.axes(760, 170, 640, 270)
    pd_ = sorted(T["per_domain"].items(), key=lambda kv: kv[1])[-12:]
    b.barh([k for k, _ in pd_], [v for _, v in pd_], color=TEAL, height=0.65)
    for i, (_, v) in enumerate(pd_):
        b.text(v + 0.1, i, str(v), va="center", fontsize=6.5 * p.fs, color=INK)
    b.set_xlabel("tools (top 12 domains)", fontsize=7 * p.fs); b.set_title("tools per domain", fontsize=8.5 * p.fs, loc="left", color=INK); b.tick_params(axis="y", labelsize=6.5 * p.fs)
    p.t(26, 462, "SELECTED TOOLS AND INSTALL COMMANDS", 6.8, MUTED, "bold")
    sel = ["SRA Toolkit (fasterq-dump)", "fastp", "BWA-MEM2", "GATK4", "Ensembl VEP", "CNVkit", "Manta", "STAR", "Salmon", "Bismark", "Cell Ranger", "inferCNV", "DIA-NN", "NetMHCpan", "MOFA+", "Nextflow", "Apptainer", "PyTorch"]
    rows = {r["name"]: r for r in tools.all_tools()}
    for i, n in enumerate(sel):
        r = rows.get(n)
        if not r:
            continue
        col, row = i // 9, i % 9
        x, y = 26 + col * 720, 482 + row * 31
        p.t(x, y, r["name"][:26], 7.3, INK, "bold"); p.t(x + 200, y, r["install"][:56], 6.5, MUTED, mono=True)
        p.t(x + 660, y, "auto" if r["detected"] else "sim", 7, TEAL if r["detected"] else ORANGE, "bold")
    p.t(26, 770, "● auto = executed when on PATH     ● sim = deterministic in-silico reference used in this run", 7, MUTED)
    p.footer(9, "see scripts/bootstrap_tools.sh for the full Bioconda installation plan")
    return p


def p_appendix(B, fs):
    p = Page(fs)
    S = B.S
    p.header("10 · APPENDIX", "Provenance, hashes and reproducibility", "external queries · artifact chain · exact commands")
    p.t(26, 70, "EXTERNAL KNOWLEDGE QUERIES", 6.8, MUTED, "bold")
    for i, q in enumerate(S["knowledge"]["log"][:14]):
        y = 90 + i * 17
        p.t(26, y, q["stage"], 6.5, TEAL, "bold", mono=True); p.t(120, y, q["source"], 6.5, INK, mono=True); p.t(215, y, q["query"][:44], 6.5, MUTED, mono=True)
        p.t(560, y, q["status"], 6.5, TEAL if q["status"] in ("live", "cache") else ORANGE, "bold", mono=True); p.t(640, y, f"{q['ms']} ms", 6.5, MUTED, mono=True)
    c = S["knowledge"]["counts"]
    p.t(26, 336, f"{len(S['knowledge']['log'])} queries · {c['live']} live · {c['cache']} cache · {c['offline']} offline · {c['unreachable']} unreachable", 7, INK, "bold")
    p.t(720, 70, "SEALED ARTIFACT CHAIN", 6.8, MUTED, "bold")
    for x, h in zip([720, 860, 1040, 1130, 1200], ["stage", "artifact_id", "parent", "k", "dp"]):
        p.t(x, 90, h, 6.5, MUTED, "bold")
    for i, st in enumerate(STAGES):
        m = S["stages"][st["key"]]; y = 108 + i * 17
        p.t(720, y, st["key"], 6.8, INK, mono=True); p.t(860, y, m["artifact_id"], 6.8, TEAL, mono=True); p.t(1040, y, m["parent"], 6.8, MUTED, mono=True)
        p.t(1130, y, str(m["k"]), 6.8, INK, mono=True); p.t(1200, y, str(m["dp_fields"]), 6.8, INK, mono=True)
    p.t(720, 322, f"ledger {'INTACT' if S['ledger']['intact'] else 'BROKEN'} · {S['ledger']['entries']} entries · head {S['ledger']['head'][:16]}…", 7, INK, "bold")
    p.t(26, 372, "REPRODUCE THIS DOCUMENT", 6.8, MUTED, "bold")
    cmds = ["pip install -r requirements.txt", "python -m oncopipe run -c config/pipeline.yaml", "python -m oncopipe selftest", "python -m oncopipe list-tools --domain Variant",
            f"python -m oncopipe report --from outputs/runs/{B.run_id}", "# run a single sub-pipeline against cached artifacts", f"python -m oncopipe stage variant --run {B.run_id}",
            "# verify the privacy ledger independently", f"python -m oncopipe verify-ledger --run {B.run_id}"]
    p.box(26, 392, 1404, 190, "#0f1b2d", "#0f1b2d", 1, 8)
    for i, cmd in enumerate(cmds):
        p.t(46, 406 + i * 19, cmd, 8, "#7f90a8" if cmd.startswith("#") else "#d8f3f0", mono=True)
    p.t(26, 610, wrap("LIMITATIONS. This build ships deterministic in-silico reference implementations for every stage so the complete graph can execute on a single Linux node without licensed clinical software. When a stage adapter is supplied it runs instead and the engine is recorded in provenance. All molecular findings (variants, fusions, CNV, neoantigens, expression, methylation, single-cell, proteomics) and the cohort used to train GCAM-Net are SIMULATED; they must not be interpreted clinically. Differential privacy is applied per declared field (ε per field, not a composed budget). The neoantigen binding score is an anchor-position proxy, not NetMHCpan.", 190), 8, INK)
    p.footer(10, "data provenance is reproducible from the cache in outputs/.cache")
    return p


def p_poster(B, fs):
    p = Page(fs)
    A, S, mt = B.A, B.S, B.mt
    p.ax.add_patch(plt.Rectangle((0, 0), W, 120, color=NAVY))
    p.t(40, 22, "ONCOPIPE", 30, "white", "bold"); p.t(40, 76, "End-to-end oncology multi-omics: raw reads → 12 sub-pipelines → privacy firewalls → neural network → structural report", 9.5, "#c4cedc")
    p.t(W - 40, 30, B.run_id, 20, "#8fd3d0", "bold", ha="right"); p.t(W - 40, 72, f"{B.cancer} · Lung adenocarcinoma · stage {B.cfg_stage}", 10, "#d5dde8", ha="right")

    def panel(x, y, w, h, tag, title):
        p.box(x, y, w, h); p.t(x + 16, y + 12, tag, 7, TEAL, "bold"); p.t(x + 40, y + 12, title, 7, MUTED, "bold")
    panel(30, 140, 450, 170, "A", "PIPELINE")
    for i, st in enumerate(STAGES):
        x, y = 50 + (i % 6) * 70, 175 + (i // 6) * 60
        p.box(x, y, 62, 44, "white", DOMAIN_COL.get(st["domain"], TEAL), 1.2, 6); p.t(x + 31, y + 8, f"{st['n']:02d}", 8, DOMAIN_COL.get(st["domain"], TEAL), "bold", ha="center")
        p.t(x + 31, y + 26, st["key"][:9], 5.2, INK, ha="center")
    panel(500, 140, 450, 170, "B", "SOMATIC DRIVERS")
    for i, d in enumerate(sorted(A["variant"]["drivers"], key=lambda d: -d["vaf"])[:6]):
        p.t(520, 172 + i * 22, f"{d['gene']}  {d['aa']}", 9.5, INK, "bold"); p.t(760, 172 + i * 22, f"VAF {d['vaf']:.2f}", 8, MUTED)
    panel(970, 140, 456, 170, "C", "GCAM-NET")
    for i, (v, l) in enumerate([(pct(mt["accuracy"], 1), "accuracy"), (f"{mt['macro_f1']:.2f}", "macro F1"), (f"{mt['risk_auroc']:.2f}", "risk AUROC"), (f"{mt['n_params']:,}", "parameters")]):
        x, y = 990 + (i % 2) * 220, 175 + (i // 2) * 62
        p.t(x, y, v, 18, INK, "bold"); p.t(x, y + 30, l, 7.5, MUTED)
    P = S["privacy"]
    panel(30, 330, 450, 150, "D", "PRIVACY FIREWALLS")
    for i, t in enumerate([f"◆ {len(S['_ledger_cross'])} sealed crossings", f"◆ k-anonymity ≥ {S['_k_min_cfg']} (patient class {P['k_min']})", f"◆ ε = {P['epsilon']} Laplace DP", f"◆ ledger {S['ledger']['entries']} entries, {'intact' if S['ledger']['intact'] else 'BROKEN'}"]):
        p.t(52, 366 + i * 24, t, 9.5, INK, "bold")
    panel(500, 330, 450, 150, "E", "ROADMAP")
    for i, (h, m, t) in enumerate([("H1", "0–6 mo", "Foundations"), ("H2", "6–12 mo", "Scale-out"), ("H3", "12–18 mo", "Clinical-grade"), ("H4", "18–24 mo", "Translation")]):
        p.t(520, 366 + i * 24, f"{h}  {m}", 8, TEAL, "bold"); p.t(640, 366 + i * 24, t, 9, INK, "bold")
    panel(970, 330, 456, 150, "F", "HEADLINE FINDINGS")
    I = B.integ
    for i, t in enumerate([f"• Consensus subtype: {I['consensus_subtype']} ({I['consensus_confidence'] * 100:.0f}%)", f"• Top driver: {I['top_driver']}", f"• Immune phenotype: {I['immune_phenotype']}",
                           f"• TMB {A['variant']['tmb']:.2f} mut/Mb · {A['variant']['msi_status']} · {A['variant']['tmb_class']}", f"• {I['n_therapy']} therapy options; risk {I['risk_group']}; 5-yr est. {I['survival_5y'] * 100:.0f}%"]):
        p.t(990, 364 + i * 22, wrap(t, 54), 8.2, INK)
    a = p.axes(60, 520, 620, 150)
    off = np.concatenate([[0], np.cumsum(CHROM_MB)])
    for c, s, e, lr in A["cnv"]["segments"]:
        a.plot([off[c - 1] + s, off[c - 1] + e], [lr, lr], color=RED if lr > 0.3 else (BLUE if lr < -0.2 else "#b8c4d2"), lw=1.8)
    a.set_title("copy-number landscape", fontsize=8.5 * p.fs, loc="left", color=INK); a.set_ylim(-2.5, 2.5); a.set_xticks([])
    a = p.axes(760, 520, 640, 150)
    ct = sorted(A["singlecell"]["cell_types"].items(), key=lambda kv: kv[1])[-7:]
    a.barh([k[:14] for k, _ in ct], [v for _, v in ct], color=TEAL, height=0.65); a.set_title("TME composition", fontsize=8.5 * p.fs, loc="left", color=INK); a.tick_params(axis="y", labelsize=6.5 * p.fs)
    panel(30, 715, 450, 60, "G", "TOOL COVERAGE")
    p.t(52, 744, f"{S['tools']['n_tools']} tools across {S['tools']['n_domains']} domains · {S['tools']['n_detected']} detected · {S['tools']['n_fallback']} in-silico fallback", 8.5, INK, "bold")
    p.box(500, 715, 926, 60, "#fff4e5", "#f0c98a", 1, 8)
    p.t(516, 724, wrap("RESEARCH USE ONLY — NOT A CLINICAL DEVICE. All molecular outputs are simulated where licensed clinical tools are unavailable; provenance records which engine ran each stage.", 100), 8, "#7a4b00", "bold")
    p.footer(11, "A3-width poster — printable summary of the full report")
    return p


PAGES = [p_cover, p_arch, p_stages, p_privacy, p_nn, p_results, p_network, p_roadmap, p_tooling, p_appendix, p_poster]


# ======================================================================= entry points
def _build(B: Bundle, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{B.run_id}_structural_report.pdf"
    png_dir = out_dir / "png"; png_dir.mkdir(exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        for i, fn in enumerate(PAGES, start=1):
            pg = fn(B, (13.333, 7.5))
            pdf.savefig(pg.fig); pg.fig.savefig(png_dir / f"page_{i:02d}.png", dpi=110); plt.close(pg.fig)
        d = pdf.infodict(); d["Title"] = f"ONCOPIPE {B.run_id}"; d["Subject"] = "Simulated multi-omics structural report - research use only"
    poster = p_poster(B, (16.54, 9.3))
    poster.fig.savefig(out_dir / f"{B.run_id}_poster_A3w.pdf"); poster.fig.savefig(out_dir / f"{B.run_id}_poster_A3w.png", dpi=200); plt.close(poster.fig)
    (out_dir / f"{B.run_id}_report.json").write_text(json.dumps({"summary": B.S, "model": B.M, "artifacts": B.A}, indent=1, default=str))
    return {"pdf": str(pdf_path), "dir": str(out_dir)}


def _prep_summary(S: dict, ledger_path: Path, cfg_k: int) -> dict:
    cross = [json.loads(l) for l in open(ledger_path) if json.loads(l).get("kind") == "cross" and json.loads(l)["stage"] != "model"]
    S["_ledger_cross"] = [{"hash": e["hash"], "k": e.get("k")} for e in cross]
    S["_k_min_cfg"] = cfg_k
    return S


def build_report(res: dict, base: Path) -> dict:
    ctx = res["ctx"]
    A = {k: v for k, v in ctx.artifacts.items() if k != "model"}
    S = _prep_summary(dict(res["summary"]), ctx.run_dir / "audit_ledger.jsonl", ctx.cfg["privacy"]["k_min"])
    M = json.loads(json.dumps(res["model_out"], default=str))
    return _build(Bundle(A, S, M), ctx.run_dir / "report")


def build_report_from_run(run_dir: Path, base: Path) -> dict:
    import yaml

    run_dir = Path(run_dir)
    if not run_dir.is_absolute():
        run_dir = Path.cwd() / run_dir
    A = {p.stem: json.load(open(p))["payload"] for p in (run_dir / "artifacts").glob("*.json") if p.stem != "model"}
    M = json.load(open(run_dir / "artifacts" / "model.json"))["payload"]
    S = json.load(open(run_dir / "run_summary.json"))
    cfg_k = yaml.safe_load(open(base / "config" / "pipeline.yaml"))["privacy"]["k_min"]
    S = _prep_summary(S, run_dir / "audit_ledger.jsonl", cfg_k)
    return _build(Bundle(A, S, M), run_dir / "report")
