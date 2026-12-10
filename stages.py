"""Twelve domain sub-pipelines.

Each stage declares its tool chain, domain, privacy-zone transition and implements
    run(ctx) -> (payload: dict, DPSpec | None)
using a deterministic in-silico reference engine. To run a real tool instead, drop
`adapters/<stage_key>.py` exposing the same `run(ctx)` signature (see adapters/README.md).

IMPORTANT: in-silico outputs are SIMULATED. They exercise the architecture (firewalls, ledger,
model, report) and must never be interpreted clinically.
"""
from __future__ import annotations

import numpy as np

from . import nn
from .core import DPSpec, Firewall, RunContext

CHROM_MB = [248.96, 242.19, 198.3, 190.21, 181.54, 170.81, 159.35, 145.14, 138.4, 133.8, 135.09, 133.28,
            114.36, 107.04, 101.99, 90.34, 83.26, 80.37, 58.62, 64.44, 46.71, 50.82]
GENE_POS = {  # (chrom, Mb) GRCh38, approximate
    "ERBB2": (17, 39.7), "EGFR": (7, 55.0), "MET": (7, 116.7), "MYC": (8, 127.7), "CCND1": (11, 69.6),
    "KRAS": (12, 25.2), "MDM2": (12, 68.8), "TERT": (5, 1.3), "NKX2-1": (14, 36.5), "CDK4": (12, 57.7),
    "CDKN2A": (9, 21.97), "PTEN": (10, 87.9), "RB1": (13, 48.3), "STK11": (19, 1.2), "SMARCA4": (19, 11.0), "NF1": (17, 31.1),
}
PATHWAY = {
    "ALK": "RTK/RAS/MAPK", "ROS1": "RTK/RAS/MAPK", "BRAF": "RTK/RAS/MAPK", "KRAS": "RTK/RAS/MAPK", "EGFR": "RTK/RAS/MAPK",
    "MET": "RTK/RAS/MAPK", "RET": "RTK/RAS/MAPK", "ERBB2": "RTK/RAS/MAPK", "NF1": "RTK/RAS/MAPK", "NRAS": "RTK/RAS/MAPK",
    "TP53": "p53/cell cycle", "CDKN2A": "p53/cell cycle", "RB1": "p53/cell cycle", "MDM2": "p53/cell cycle",
    "KEAP1": "other", "STK11": "other", "SMARCA4": "other", "ARID1A": "other", "RBM10": "other", "MTOR": "other",
}
BACKGROUND_GENES = ["TP53", "KRAS", "EGFR", "STK11", "NF1", "RBM10", "SMARCA4", "ARID1A", "MTOR", "NRAS", "MSH6", "RNF43",
                    "KMT2D", "CREBBP", "PIK3CA", "ATM", "BRCA2", "PTPRD", "LRP1B", "CSMD3", "TTN", "MUC16", "RYR2", "ZFHX4"]
AA = "ACDEFGHIKLMNPQRSTVWY"

# knowledge-base actionability (illustrative local table, NOT a substitute for OncoKB / CIViC lookups)
ACTIONABLE = {
    ("BRAF", "V600E"): ("dabrafenib + trametinib", "Level 1 (NSCLC)"),
    ("EGFR", "L858R"): ("osimertinib", "Level 1"),
    ("KRAS", "G12C"): ("sotorasib / adagrasib", "Level 1"),
    ("MET", "exon14"): ("capmatinib / tepotinib", "Level 1"),
}
GENE_LEVEL = {
    "KEAP1": ("glutaminase / mTOR inhibitors (preclinical)", "Level 4 (investigational)"),
    "CDKN2A": ("CDK4/6 inhibitors (investigational)", "Level 4 (investigational)"),
    "STK11": ("mTOR inhibitors (investigational)", "Level 4 (investigational)"),
}
FUSION_POOL = [("EML4", "ALK", "alectinib / lorlatinib", "Level 1"), ("CD74", "ROS1", "crizotinib / entrectinib", "Level 1"),
               ("KIF5B", "RET", "selpercatinib / pralsetinib", "Level 1"), ("SLC34A2", "ROS1", "crizotinib / entrectinib", "Level 1"),
               ("CCDC6", "RET", "selpercatinib / pralsetinib", "Level 1"), ("TPM3", "NTRK1", "larotrectinib / entrectinib", "Level 1")]
CELL_TYPES = [("Malignant epithelial", .54), ("CD8+ T", .11), ("CD4+ T", .06), ("Fibroblast", .05), ("Macrophage M2", .045),
              ("Macrophage M1", .045), ("NK", .035), ("Endothelial", .03), ("Regulatory T", .03), ("Dendritic", .02),
              ("B plasma", .018), ("Mast", .01)]
HLA = ["HLA-A*02:01", "HLA-A*01:01", "HLA-A*03:01", "HLA-A*24:02", "HLA-B*07:02", "HLA-B*08:01", "HLA-B*44:02",
       "HLA-B*35:01", "HLA-C*07:01", "HLA-C*04:01", "HLA-C*05:01", "HLA-C*03:04"]
STAGE_BASE_5Y = {"IA": 0.90, "IB": 0.78, "IIA": 0.66, "IIB": 0.56, "IIIA": 0.36, "IIIB": 0.26, "IV": 0.08}


def _clip(x, lo, hi):
    return float(min(max(x, lo), hi))


# =========================================================================== 01 ingest / QC
def run_ingest(ctx: RunContext):
    cfg, rng = ctx.cfg, ctx.rng("ingest_qc")
    case = cfg["case"]
    ids = case["identifiers"]
    year = int(ids["dob"][:4])
    age = 2026 - year - (1 if ids["dob"][5:] > "12-09" else 0)
    zip3 = ids["zip"][:3]
    # reference population for k-anonymity (synthetic registry of 8,000 comparable patients)
    prng = ctx.rng("population")
    ages = np.clip(prng.normal(64, 10, 8000), 30, 90).astype(int)
    zips = prng.choice(["941", "940", "945", "946", "950", "951"], 8000)
    sexes = prng.choice(["F", "M"], 8000)
    stages = prng.choice(["I", "II", "III", "IV"], 8000, p=[.35, .2, .25, .2])
    pop = [Firewall.generalise(int(a), z + "00", s, st) for a, z, s, st in zip(ages, zips, sexes, stages)]
    qi = Firewall.generalise(age, ids["zip"], case["sex"], cfg["stage"])
    k = ctx.firewall.k_anonymity(qi, pop)
    ctx.firewall.k_value = k
    ctx.meta["population_k"] = {"patient_class": k, "classes": len(set(pop))}
    kn = ctx.knowledge
    kn.ncbi("ingest_qc", f"{cfg['cancer_type']} whole exome sequencing protocol")
    kn.ncbi("ingest_qc", f"{cfg['cancer_type']} RNA-seq dataset")
    payload = {
        "identifiers": dict(ids), "notes": case["notes"].strip(),
        "quasi_identifiers": {"age_band": qi[0], "zip3": qi[1], "sex": qi[2], "stage_group": qi[3]},
        "cancer_type": cfg["cancer_type"], "stage": cfg["stage"], "platform": cfg["platform"],
        "reads_total": 1_000_000_000, "q30": round(_clip(rng.normal(95.2, 0.4), 90, 99), 2),
        "gc": round(_clip(rng.normal(40.7, 0.8), 36, 46), 2), "coverage_tumour": int(rng.normal(80, 3)),
        "tools": ["fastp", "FastQC", "MultiQC"],
    }
    return payload, None


# =========================================================================== 02 alignment
def run_alignment(ctx: RunContext):
    rng = ctx.rng("alignment")
    qc = ctx.load("ingest_qc")
    depth = qc["coverage_tumour"] * rng.uniform(0.86, 0.93)
    payload = {"mapped_pct": round(_clip(rng.normal(99.5, 0.15), 97, 100), 2), "mean_depth": int(round(depth)),
               "pct_exome_30x": round(_clip(rng.normal(94.7, 0.8), 80, 100), 1),
               "duplicates_pct": round(_clip(rng.normal(5.6, 0.7), 1, 25), 1), "reference": "GRCh38", "insert_size": int(rng.normal(310, 12))}
    return payload, DPSpec({"mapped_pct": (90, 100), "mean_depth": (0, 400), "pct_exome_30x": (0, 100), "duplicates_pct": (0, 50)}, {"mean_depth"})


# =========================================================================== 03 somatic variants
def run_variant(ctx: RunContext):
    rng, cfg = ctx.rng("variant"), ctx.cfg
    tmb = float(np.clip(rng.lognormal(np.log(3.0), 0.35), 0.5, 40))
    n_calls = int(round(tmb * 30))
    spiked = [tuple(d) for d in cfg["case"].get("spiked_drivers", [])]
    n_indel = int(rng.binomial(n_calls, 0.03))
    variants = []
    for g, aa, vaf in spiked:
        variants.append({"gene": g, "aa": aa, "vaf": float(vaf), "type": "SNV", "driver": True, "pathway": PATHWAY.get(g, "other")})
    while len(variants) < n_calls:
        g = BACKGROUND_GENES[int(rng.integers(len(BACKGROUND_GENES)))]
        ref, alt = rng.choice(list(AA), 2, replace=False)
        aa = f"{ref}{int(rng.integers(5, 900))}{alt}"
        variants.append({"gene": g, "aa": aa, "vaf": float(np.clip(rng.beta(2, 4) * 0.6, 0.04, 0.6)),
                         "type": "indel" if len(variants) >= n_calls - n_indel else "SNV", "driver": False,
                         "pathway": PATHWAY.get(g, "other")})
    if not spiked:  # fallback: pick LUAD drivers
        for i in rng.choice(len(BACKGROUND_GENES), 3, replace=False):
            variants[i]["driver"] = True
    drivers = [v for v in variants if v["driver"]]
    msi = _clip(rng.beta(1.2, 18), 0, 1)
    hrd = _clip(rng.beta(2, 7), 0, 1)
    sig = rng.dirichlet([6, 3, 1.2, 1.0, 0.6])
    payload = {
        "n_calls": n_calls, "n_snv": n_calls - n_indel, "n_indel": n_indel, "tmb": round(n_calls / 30.0, 5),
        "tmb_class": "TMB-H" if n_calls / 30 >= 10 else ("TMB-I" if n_calls / 30 >= 6 else "TMB-L"),
        "msi": round(msi, 5), "msi_status": "MSI-H" if msi >= 0.2 else "MSS", "hrd": round(hrd, 5),
        "n_drivers": len(drivers), "drivers": drivers, "variants": variants,
        "signatures": dict(zip(["SBS4 (tobacco)", "SBS1 (ageing)", "SBS2/13 (APOBEC)", "SBS3 (HRD)", "other"], np.round(sig, 4).tolist())),
        "callers": ["Mutect2", "Strelka2"],
    }
    return payload, DPSpec({"tmb": (0, 60), "msi": (0, 1), "hrd": (0, 1)})


# =========================================================================== 04 annotation
def run_annotation(ctx: RunContext):
    var = ctx.load("variant")
    kn = ctx.knowledge
    for g in [d["gene"] for d in var["drivers"] if d["gene"] in ("ALK", "ROS1")][:2]:
        kn.ensembl("annotation", g)
        kn.uniprot("annotation", g)
        kn.opentargets("annotation", g)
    if any(d["gene"] == "ALK" for d in var["drivers"]):
        kn.ncbi("annotation", "LUAD ALK resistance mechanism")
    actionable = []
    for d in var["drivers"]:
        hit = ACTIONABLE.get((d["gene"], d["aa"])) or GENE_LEVEL.get(d["gene"])
        if hit:
            actionable.append({"gene": d["gene"], "alteration": d["aa"], "therapy": hit[0], "level": hit[1],
                               "pathway": d["pathway"], "source": "local-table"})
    payload = {"n_annotated": var["n_calls"], "actionable": actionable, "n_actionable": len(actionable),
               "n_pathways": len({a["pathway"] for a in actionable}),
               "consequences": {"missense": int(var["n_calls"] * 0.78), "nonsense": int(var["n_calls"] * 0.06),
                                "frameshift": var["n_indel"], "splice": int(var["n_calls"] * 0.03)},
               "databases": ["VEP", "ClinVar", "OncoKB", "CIViC", "COSMIC"]}
    return payload, None


# =========================================================================== 05 copy number
def run_cnv(ctx: RunContext):
    rng, cfg = ctx.rng("cnv"), ctx.cfg
    purity = _clip(rng.normal(0.6, 0.06), 0.25, 0.95)
    ploidy = _clip(rng.normal(3.3, 0.35), 1.6, 5.5)
    amps = [(g, float(cn)) for g, cn in cfg["case"].get("spiked_amplifications", [["ERBB2", 7]])]
    dels = [g for g in rng.choice(["CDKN2A", "PTEN", "RB1", "STK11", "SMARCA4", "NF1"], 2, replace=False)]
    segs = []
    arm = rng.normal(0, 0.09, 22)
    for c, L in enumerate(CHROM_MB, start=1):
        edges = np.sort(np.concatenate([[0, L], rng.uniform(5, L - 5, int(rng.integers(3, 9)))]))
        for a, b in zip(edges[:-1], edges[1:]):
            segs.append([c, round(float(a), 2), round(float(b), 2), round(float(arm[c - 1] + rng.normal(0, 0.1)), 3)])
    for g, cn in amps:
        ch, pos = GENE_POS[g]
        segs.append([ch, round(pos - 1.2, 2), round(pos + 1.2, 2), round(float(np.log2(cn / ploidy)), 3)])
    for g in dels:
        ch, pos = GENE_POS[g]
        segs.append([ch, round(pos - 0.8, 2), round(pos + 0.8, 2), -1.4])
    payload = {"purity": round(purity, 5), "ploidy": round(ploidy, 5), "wgd": bool(ploidy > 3.0),
               "loh_fraction": round(_clip(rng.normal(0.35, 0.06), 0.02, 0.9), 5),
               "cnv_burden": round(_clip(rng.normal(0.32, 0.06), 0.02, 0.9), 5),
               "amplifications": [{"gene": g, "cn": cn} for g, cn in amps],
               "deletions": [{"gene": g, "type": "homdel"} for g in dels],
               "n_amp": len(amps), "n_del": len(dels), "segments": segs, "tools": ["CNVkit", "FACETS", "ASCAT", "PureCN"]}
    return payload, DPSpec({"purity": (0.05, 0.99), "ploidy": (1.5, 6), "loh_fraction": (0, 1), "cnv_burden": (0, 1)})


# =========================================================================== 06 SV & fusions
def run_fusion(ctx: RunContext):
    rng = ctx.rng("fusion")
    n_sv = int(rng.poisson(28)) + 1
    picks = rng.choice(len(FUSION_POOL), 2, replace=False)
    fusions = []
    for i in picks:
        five, three, drug, lvl = FUSION_POOL[int(i)]
        fusions.append({"name": f"{five}-{three}", "five": five, "three": three, "kinase": True, "druggable": True,
                        "therapy": drug, "level": lvl, "support_reads": int(rng.integers(18, 90)), "callers": ["STAR-Fusion", "Arriba"]})
    payload = {"n_sv": n_sv, "sv_per_mb": round(n_sv / 30.0, 5), "n_fusions": len(fusions), "n_druggable": sum(f["druggable"] for f in fusions),
               "fusions": fusions, "sv_types": {"DEL": int(n_sv * .35), "DUP": int(n_sv * .2), "INV": int(n_sv * .2), "BND": n_sv - int(n_sv * .35) - int(n_sv * .2) - int(n_sv * .2)}}
    return payload, DPSpec({"sv_per_mb": (0, 5)})


# =========================================================================== 07 methylation
def run_methylation(ctx: RunContext):
    rng = ctx.rng("methylation")
    genes = ["MGMT", "CDKN2A", "MLH1", "BRCA1", "RASSF1", "GATA6", "HNF1A", "CDH1", "ESR1"]
    base = {"MGMT": .40, "CDKN2A": .40, "MLH1": .45, "BRCA1": .10, "RASSF1": .60, "GATA6": .40, "HNF1A": .09, "CDH1": .22, "ESR1": .03}
    promoters = {g: round(_clip(base[g] + rng.normal(0, 0.06), 0.01, 0.98), 4) for g in genes}
    silenced = [g for g, b in promoters.items() if b >= 0.7]
    gb = _clip(rng.normal(0.53, 0.03), 0.2, 0.9)
    cimp = int(len(silenced) >= 3 and gb > 0.6)
    payload = {"global_methylation": round(gb, 5), "promoters": promoters, "silenced": silenced, "silenced_promoters": len(silenced),
               "cimp": cimp, "mgmt_methylated": int(promoters["MGMT"] >= 0.5), "silence_threshold": 0.7,
               "array": "Illumina EPIC", "tools": ["SeSAMe", "minfi"]}
    ctx.knowledge.ncbi("methylation", "LUAD methylation EPIC array")
    return payload, DPSpec({"global_methylation": (0, 1)})


# =========================================================================== 08 transcriptome
def run_rna(ctx: RunContext):
    rng = ctx.rng("rna")
    cnv = ctx.load("cnv")
    var = ctx.load("variant")
    immune, stromal, prolif = (_clip(rng.normal(m, 0.08), 0.02, 0.98) for m in (0.62, 0.15, 0.19))
    erbb2 = any(a["gene"] == "ERBB2" for a in cnv["amplifications"])
    subtype = "ERBB2-amplified" if erbb2 else ("Proximal-inflammatory" if immune > 0.55 else ("Proximal-proliferative" if prolif > 0.45 else "Terminal respiratory unit"))
    names = [d["gene"] for d in var["drivers"]] + ["ERBB2", "MLH1", "KMT2D", "CREBBP"] + [f"GENE{i}" for i in range(60)]
    seen, de = set(), []
    for g in names:
        if g in seen:
            continue
        seen.add(g)
        lfc = float(rng.normal(3.0, 2.4)) if rng.random() < 0.75 else float(-abs(rng.normal(3, 0.6)))
        de.append({"gene": g, "log2fc": round(lfc, 3), "padj_log10": round(float(rng.uniform(1.4, 6.4)), 3)})
        if len(de) == 40:
            break
    ctx.knowledge.ncbi("rna", "LUAD immune microenvironment transcriptome")
    payload = {"n_de": 74, "subtype": subtype, "immune_score": round(immune, 5), "stromal_score": round(stromal, 5),
               "proliferation": round(prolif, 5), "de_top": de, "tools": ["STAR", "Salmon", "DESeq2", "ESTIMATE", "ssGSEA"]}
    return payload, DPSpec({"immune_score": (0, 1), "stromal_score": (0, 1), "proliferation": (0, 1)})


# =========================================================================== 09 single cell
def run_singlecell(ctx: RunContext):
    rng = ctx.rng("singlecell")
    n = int(rng.normal(4549, 60))
    base = np.array([f for _, f in CELL_TYPES])
    frac = rng.dirichlet(base * 400)
    types = {name: round(float(f), 5) for (name, _), f in zip(CELL_TYPES, frac)}
    t = types["CD8+ T"] + types["CD4+ T"] + types["Regulatory T"]
    payload = {"n_cells": n, "n_clusters": 12, "cell_types": types, "malignant_fraction": round(types["Malignant epithelial"], 5),
               "cd8_fraction": round(types["CD8+ T"], 5), "t_cell_fraction": round(t, 5), "tools": ["Cell Ranger", "Scanpy", "Harmony", "inferCNV"]}
    return payload, DPSpec({"malignant_fraction": (0, 1), "cd8_fraction": (0, 1)})


# =========================================================================== 10 proteomics
def run_proteomics(ctx: RunContext):
    rng = ctx.rng("proteomics")
    cnv = ctx.load("cnv")
    pool = ["EGFR", "MET", "ERBB2", "FGFR3", "ALK", "ROS1", "BRAF", "TACSTD2", "CD274", "CDH6"]
    amp = [a["gene"] for a in cnv["amplifications"] if a["gene"] in pool]
    others = [g for g in pool if g not in amp]
    targets = amp + [others[int(i)] for i in rng.choice(len(others), 4, replace=False)]
    payload = {"n_proteins": int(rng.normal(8214, 90)), "n_phosphosites": int(rng.normal(12906, 120)),
               "rna_protein_r": round(_clip(rng.normal(0.52, 0.03), 0.05, 0.95), 5), "druggable_targets": targets[:5],
               "tools": ["MaxQuant", "DIA-NN", "MSstats", "OpenMS"]}
    return payload, DPSpec({"rna_protein_r": (0, 1)})


# =========================================================================== 11 neoantigen
def _binding_proxy(peptide: str, rng) -> float:
    """Toy anchor-position proxy for MHC-I affinity (nM). NOT NetMHCpan; replace via adapter."""
    hyd = dict(zip("AVILMFWYC", [1.8, 4.2, 4.5, 3.8, 1.9, 2.8, -0.9, -1.3, 2.5]))
    score = hyd.get(peptide[1], 0) * 0.45 + hyd.get(peptide[-1], 0) * 0.55 + 0.3 * rng.normal()
    return float(np.exp(5.1 - 0.95 * score + 0.9 * rng.normal()))


def run_neoantigen(ctx: RunContext):
    rng = ctx.rng("neoantigen")
    var = ctx.load("variant")
    alleles = [HLA[i] for i in sorted(rng.choice(len(HLA), 6, replace=False))]
    mis = [v for v in var["variants"] if v["type"] == "SNV"]
    pick = rng.choice(len(mis), size=min(25, len(mis)), replace=False)
    neo = []
    for i in pick:
        v = mis[int(i)]
        pep = list("".join(rng.choice(list(AA), 9)))
        pep[int(rng.integers(0, 9))] = v["aa"][-1]
        pep = "".join(pep)
        aff = _binding_proxy(pep, rng)
        neo.append({"gene": v["gene"], "mutation": v["aa"], "peptide": pep, "allele": alleles[int(rng.integers(6))],
                    "affinity_nm": round(aff, 1), "foreignness": round(float(rng.uniform(0.2, 0.95)), 3), "vaf": v["vaf"],
                    "strong": bool(aff < 50)})
    for n in neo:
        n["score"] = round(float((1 - np.log10(max(n["affinity_nm"], 1)) / 4.0) * n["foreignness"] * (0.5 + n["vaf"])), 4)
    neo.sort(key=lambda r: -r["score"])
    payload = {"hla_alleles": alleles, "neoepitopes": neo, "n_neoepitopes": len(neo),
               "strong_binders": sum(n["strong"] for n in neo), "n_vaccine_candidates": min(12, len(neo)),
               "vaccine_candidates": neo[:12], "mean_foreignness": round(float(np.mean([n["foreignness"] for n in neo])), 4),
               "engine_note": "binding affinity from anchor-position proxy (in-silico), not NetMHCpan"}
    return payload, DPSpec({"mean_foreignness": (0, 1)})


# =========================================================================== 12 integration
def feature_vector(ctx: RunContext) -> np.ndarray:
    a = ctx.load
    v, c, f, r, m, p, s, n = (a("variant"), a("cnv"), a("fusion"), a("rna"), a("methylation"), a("proteomics"), a("singlecell"), a("neoantigen"))
    d = {"tmb": v["tmb"], "msi": v["msi"], "hrd": v["hrd"], "n_drivers": v["n_drivers"],
         "purity": c["purity"], "ploidy": c["ploidy"], "loh_fraction": c["loh_fraction"], "cnv_burden": c["cnv_burden"],
         "n_fusions": f["n_fusions"], "sv_per_mb": f["sv_per_mb"], "n_amp": c["n_amp"], "n_del": c["n_del"],
         "immune_score": r["immune_score"], "stromal_score": r["stromal_score"], "proliferation": r["proliferation"], "rna_protein_r": p["rna_protein_r"],
         "global_methylation": m["global_methylation"], "mgmt_methylated": m["mgmt_methylated"], "cimp": m["cimp"], "silenced_promoters": m["silenced_promoters"],
         "malignant_fraction": s["malignant_fraction"], "cd8_fraction": s["cd8_fraction"], "n_neoepitopes": n["n_neoepitopes"], "strong_binders": n["strong_binders"]}
    return np.array([float(d[k]) for k in nn.FEATURES])


def run_integration(ctx: RunContext):
    rng = ctx.rng("integration")
    x = feature_vector(ctx)
    X, *_ = nn.make_cohort(ctx.cfg["model"]["cohort_size"], ctx.rng("cohort"))
    Z = np.vstack([X, x[None]])
    Zs = (Z - Z[:-1].mean(0)) / (Z[:-1].std(0) + 1e-9)
    U, S, Vt = np.linalg.svd(Zs[:-1], full_matrices=False)
    k = 5
    scores = (Zs[-1:] @ Vt[:k].T)[0]
    ev = (S[:k] ** 2) / (S ** 2).sum()
    views = {}
    for mod, feats in nn.MODALITIES.items():
        idx = [nn.FEATURES.index(f) for f in feats]
        views[mod] = [round(float((Vt[i][idx] ** 2).sum()), 4) for i in range(k)]
    # consensus subtype from driver / fusion / amplification evidence
    var, cnv, fus, ann = ctx.load("variant"), ctx.load("cnv"), ctx.load("fusion"), ctx.load("annotation")
    ev_scores: dict[str, float] = {}
    hotspot = {(g, a) for (g, a) in ACTIONABLE}
    for d in var["drivers"]:
        w = 1.6 if (d["gene"], d["aa"]) in hotspot else 0.25
        ev_scores[f"{d['gene']}-{d['aa']}"] = w * (0.5 + d["vaf"])
    for f in fus["fusions"]:
        ev_scores[f["name"] + " fusion"] = 1.3 + 0.01 * f["support_reads"]
    for a in cnv["amplifications"]:
        ev_scores[f"{a['gene']}-amplified"] = 0.4 * np.log2(a["cn"]) / 2.0 + 0.2
    names = list(ev_scores)
    vals = np.array([ev_scores[n] for n in names])
    prob = np.exp(vals * 2.0) / np.exp(vals * 2.0).sum()
    order = np.argsort(-prob)
    consensus, conf = names[int(order[0])], float(prob[order[0]])
    # driver ranking (VAF x pathway centrality x actionability)
    ranking = []
    for d in var["drivers"]:
        act = 1.5 if any(a["gene"] == d["gene"] for a in ann["actionable"]) else 1.0
        ranking.append({"gene": d["gene"], "score": round(d["vaf"] * act * (1.3 if d["pathway"] != "other" else 1.0), 4), "pathway": d["pathway"]})
    ranking.sort(key=lambda r: -r["score"])
    # therapy options
    therapy = [{"target": f"{a['gene']} {a['alteration']}", "therapy": a["therapy"], "level": a["level"]} for a in ann["actionable"]]
    therapy += [{"target": f["name"], "therapy": f["therapy"], "level": f["level"]} for f in fus["fusions"]]
    therapy += [{"target": f"{a['gene']} amplification", "therapy": "HER2-directed therapy (e.g. trastuzumab deruxtecan)" if a["gene"] == "ERBB2" else "see literature", "level": "Level 3 (amplification)"} for a in cnv["amplifications"]]
    if var["tmb_class"] == "TMB-H":
        therapy.append({"target": "TMB-high", "therapy": "immune checkpoint inhibitor", "level": "Level 2"})
    therapy.sort(key=lambda t: t["level"])
    therapy = therapy[:5]
    risk = float(nn.latent_risk(x))
    base = STAGE_BASE_5Y.get(ctx.cfg["stage"], 0.5)
    surv = _clip(base + 0.35 * (0.5 - risk), 0.03, 0.97)
    ctx.knowledge.gdc("integration", f"TCGA-{ctx.cfg['cancer_type']}")
    ctx.knowledge.cbioportal("integration", "CDKN2A", ctx.cfg["cancer_type"])
    ctx.knowledge.ncbi("integration", f"{ctx.cfg['cancer_type']} {consensus} multi-omics subtype outcome")
    immune = r_im = ctx.load("rna")["immune_score"]
    payload = {"consensus_subtype": consensus, "consensus_confidence": round(conf, 4), "candidates": {n: round(float(p), 4) for n, p in zip(names, prob)},
               "top_driver": ranking[0]["gene"] if ranking else None, "driver_ranking": ranking, "therapy_options": therapy,
               "n_therapy": len(therapy), "risk_index": round(risk, 5),
               "risk_group": "low" if risk < 0.33 else ("intermediate" if risk < 0.66 else "high"),
               "survival_5y": round(surv, 5), "immune_phenotype": "inflamed" if immune >= 0.5 else "excluded/desert",
               "factors": {"scores": np.round(scores, 3).tolist(), "variance_explained": np.round(ev, 4).tolist(), "view_loadings": views},
               "method": "SVD (MOFA-style latent factors on standardised cohort matrix)"}
    return payload, DPSpec({"risk_index": (0, 1), "survival_5y": (0, 1), "consensus_confidence": (0, 1)})


# =========================================================================== registry
def _s(fmt):
    return fmt


STAGES = [
    dict(key="ingest_qc", n=1, title="Raw acquisition & read QC", chain="SRA Toolkit · GDC client · fastp · FastQC · MultiQC", domain="DNA",
         src="raw", dst="deidentified", run=run_ingest, bins=["fasterq-dump", "gdc-client", "fastp", "fastqc", "multiqc"],
         summ=lambda p: f"{p['reads_total'] / 1e9:.0f}G reads, Q30 {p['q30']:.1f}%, GC {p['gc']:.1f}%, ~{p['coverage_tumour']}x tumour coverage after trimming."),
    dict(key="alignment", n=2, title="Alignment & coverage", chain="BWA-MEM2 · samtools · Picard · mosdepth", domain="DNA",
         src="deidentified", dst="deidentified", run=run_alignment, bins=["bwa-mem2", "samtools", "picard", "mosdepth"],
         summ=lambda p: f"{p['mapped_pct']:.2f}% mapped, {p['mean_depth']}x mean depth, {p['pct_exome_30x']:.1f}% of the exome >=30x, {p['duplicates_pct']:.1f}% duplicates."),
    dict(key="variant", n=3, title="Somatic variant calling", chain="Mutect2 · Strelka2 · bcftools · SigProfiler", domain="DNA",
         src="deidentified", dst="deidentified", run=run_variant, bins=["gatk", "configureStrelkaSomaticWorkflow.py", "bcftools"],
         summ=lambda p: f"{p['n_calls']} somatic calls ({p['n_snv']} SNV / {p['n_indel']} indel), TMB {p['tmb']:.2f} mut/Mb ({p['tmb_class']}), {p['msi_status']}, {p['n_drivers']} drivers."),
    dict(key="annotation", n=4, title="Annotation & actionability", chain="VEP · ClinVar · OncoKB · CIViC · COSMIC", domain="DNA",
         src="deidentified", dst="aggregate", run=run_annotation, bins=["vep"],
         summ=lambda p: f"{p['n_annotated']} variants annotated; {p['n_actionable']} actionable findings across {p['n_pathways']} pathways."),
    dict(key="cnv", n=5, title="Copy number & LOH", chain="CNVkit · FACETS · ASCAT · PureCN", domain="DNA",
         src="deidentified", dst="aggregate", run=run_cnv, bins=["cnvkit.py"],
         summ=lambda p: f"Purity {p['purity']:.2f}, ploidy {p['ploidy']:.2f}{' with WGD' if p['wgd'] else ''}; {p['n_amp']} amplifications, {p['n_del']} deletions, LOH {p['loh_fraction'] * 100:.0f}% of genome."),
    dict(key="fusion", n=6, title="SV & gene fusions", chain="Manta · DELLY · GRIDSS · STAR-Fusion · Arriba", domain="DNA",
         src="deidentified", dst="aggregate", run=run_fusion, bins=["configManta.py", "delly", "STAR-Fusion", "arriba"],
         summ=lambda p: f"{p['n_sv']} structural variants; {p['n_fusions']} fusion calls, {p['n_druggable']} druggable kinase fusions."),
    dict(key="methylation", n=7, title="DNA methylation", chain="Bismark · SeSAMe · minfi · methylKit", domain="EPI",
         src="deidentified", dst="aggregate", run=run_methylation, bins=["bismark"],
         summ=lambda p: f"Global beta {p['global_methylation']:.2f} ({'high' if p['global_methylation'] > 0.65 else 'intermediate' if p['global_methylation'] > 0.4 else 'low'}), CIMP-{'positive' if p['cimp'] else 'negative'}; MGMT {'methylated' if p['mgmt_methylated'] else 'unmethylated'}; {p['silenced_promoters']} promoters silenced."),
    dict(key="rna", n=8, title="Transcriptome & immune context", chain="STAR · Salmon · DESeq2 · ESTIMATE · ssGSEA", domain="RNA",
         src="deidentified", dst="aggregate", run=run_rna, bins=["STAR", "salmon"],
         summ=lambda p: f"{p['n_de']} DE genes; expression subtype {p['subtype']}; immune score {p['immune_score']:.2f}, stromal {p['stromal_score']:.2f}, proliferation {p['proliferation']:.2f}."),
    dict(key="singlecell", n=9, title="Single-cell resolution", chain="Cell Ranger · Scanpy · Harmony · inferCNV", domain="SINGLE-CELL",
         src="deidentified", dst="aggregate", run=run_singlecell, bins=["cellranger"],
         summ=lambda p: f"{p['n_cells']} cells in {p['n_clusters']} clusters; {p['malignant_fraction'] * 100:.0f}% malignant, {p['t_cell_fraction'] * 100:.0f}% T cells."),
    dict(key="proteomics", n=10, title="Proteome & phosphoproteome", chain="MaxQuant · DIA-NN · MSstats · OpenMS", domain="PROT",
         src="deidentified", dst="aggregate", run=run_proteomics, bins=["diann", "maxquantcmd"],
         summ=lambda p: f"{p['n_proteins']:,} proteins and {p['n_phosphosites']:,} phosphosites; RNA-protein concordance r={p['rna_protein_r']:.2f}; druggable surface targets: {', '.join(p['druggable_targets'])}."),
    dict(key="neoantigen", n=11, title="Neoantigen & immunogenicity", chain="OptiType · NetMHCpan · MHCflurry · pVACseq", domain="IMMUNO",
         src="deidentified", dst="aggregate", run=run_neoantigen, bins=["OptiTypePipeline.py", "netMHCpan", "mhcflurry-predict", "pvacseq"],
         summ=lambda p: f"{p['n_neoepitopes']} neoepitopes from {len(p['hla_alleles'])} HLA alleles; {p['strong_binders']} strong binders; {p['n_vaccine_candidates']} vaccine candidates."),
    dict(key="integration", n=12, title="Multi-omics integration", chain="MOFA+ · mixOmics · SNF · ComBat", domain="INTEGRATION",
         src="aggregate", dst="model", run=run_integration, bins=[],
         summ=lambda p: f"Consensus subtype {p['consensus_subtype']} ({p['consensus_confidence'] * 100:.0f}% confidence); top driver {p['top_driver']}; {p['n_therapy']} therapy options; 5-year survival estimate {p['survival_5y'] * 100:.0f}%."),
]
