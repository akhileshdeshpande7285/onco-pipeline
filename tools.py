"""Tool catalogue: 105 tools across 33 domains, PATH auto-detection and install hints.

Entry format:  "Domain": [ (display name, binary, install-hint), ... ]
install-hint default is `conda install -c bioconda <binary>`.
"""
from __future__ import annotations

import shutil

C = "conda install -c bioconda "
P = "pip install "

CATALOG: dict[str, list[tuple[str, str, str]]] = {
    "Acquisition": [
        ("SRA Toolkit (fasterq-dump)", "fasterq-dump", C + "sra-tools"),
        ("GDC client", "gdc-client", "download from gdc.cancer.gov"),
        ("ENA browser tools", "enaDataGet", P + "enaBrowserTools"),
        ("Aspera CLI", "ascp", "download from IBM Aspera"),
    ],
    "QC": [
        ("fastp", "fastp", C + "fastp"),
        ("FastQC", "fastqc", C + "fastqc"),
        ("MultiQC", "multiqc", P + "multiqc"),
        ("Picard", "picard", C + "picard"),
        ("Qualimap", "qualimap", C + "qualimap"),
        ("FastQ Screen", "fastq_screen", C + "fastq-screen"),
    ],
    "Alignment": [
        ("BWA-MEM2", "bwa-mem2", C + "bwa-mem2"),
        ("samtools", "samtools", C + "samtools"),
        ("mosdepth", "mosdepth", C + "mosdepth"),
    ],
    "Somatic SNV/indel": [
        ("GATK4", "gatk", C + "gatk4"),
        ("Strelka2", "configureStrelkaSomaticWorkflow.py", C + "strelka"),
        ("VarScan2", "varscan", C + "varscan"),
        ("VarDict", "vardict", C + "vardict"),
        ("LoFreq", "lofreq", C + "lofreq"),
        ("bcftools", "bcftools", C + "bcftools"),
    ],
    "Annotation": [
        ("Ensembl VEP", "vep", C + "ensembl-vep"),
        ("SnpEff", "snpEff", C + "snpeff"),
        ("ANNOVAR", "table_annovar.pl", "academic download"),
    ],
    "Signatures": [
        ("SigProfiler", "SigProfilerExtractor", P + "SigProfilerExtractor"),
        ("deconstructSigs", "Rscript", "R: BiocManager::install('deconstructSigs')"),
    ],
    "CNV": [
        ("CNVkit", "cnvkit.py", C + "cnvkit"),
        ("FACETS", "Rscript", "R: devtools::install_github('mskcc/facets')"),
        ("ASCAT", "Rscript", "R: devtools::install_github('VanLoo-lab/ascat')"),
        ("PureCN", "Rscript", "R: BiocManager::install('PureCN')"),
    ],
    "Structural variants": [
        ("Manta", "configManta.py", C + "manta"),
        ("DELLY", "delly", C + "delly"),
        ("GRIDSS", "gridss", C + "gridss"),
    ],
    "Fusion": [
        ("STAR-Fusion", "STAR-Fusion", C + "star-fusion"),
        ("Arriba", "arriba", C + "arriba"),
        ("FusionCatcher", "fusioncatcher", C + "fusioncatcher"),
    ],
    "Methylation": [
        ("Bismark", "bismark", C + "bismark"),
        ("SeSAMe", "Rscript", "R: BiocManager::install('sesame')"),
        ("minfi", "Rscript", "R: BiocManager::install('minfi')"),
        ("methylKit", "Rscript", "R: BiocManager::install('methylKit')"),
        ("DSS", "Rscript", "R: BiocManager::install('DSS')"),
        ("ChAMP", "Rscript", "R: BiocManager::install('ChAMP')"),
    ],
    "Quantification": [
        ("Salmon", "salmon", C + "salmon"),
        ("kallisto", "kallisto", C + "kallisto"),
        ("featureCounts", "featureCounts", C + "subread"),
        ("RSEM", "rsem-calculate-expression", C + "rsem"),
    ],
    "Expression / DE": [
        ("STAR", "STAR", C + "star"),
        ("DESeq2", "Rscript", "R: BiocManager::install('DESeq2')"),
        ("edgeR", "Rscript", "R: BiocManager::install('edgeR')"),
    ],
    "Immune deconvolution": [
        ("ESTIMATE", "Rscript", "R: install.packages('estimate', repos='R-Forge')"),
        ("CIBERSORTx", "docker", "docker pull cibersortx/fractions"),
    ],
    "Pathway": [
        ("GSVA / ssGSEA", "Rscript", "R: BiocManager::install('GSVA')"),
        ("clusterProfiler", "Rscript", "R: BiocManager::install('clusterProfiler')"),
    ],
    "Splicing": [
        ("rMATS", "rmats.py", C + "rmats"),
        ("SpliceAI", "spliceai", P + "spliceai"),
    ],
    "Single cell": [
        ("Cell Ranger", "cellranger", "download from 10x Genomics"),
        ("Scanpy", "python", P + "scanpy"),
        ("Seurat", "Rscript", "R: install.packages('Seurat')"),
        ("Harmony", "python", P + "harmonypy"),
        ("inferCNV", "Rscript", C + "bioconductor-infercnv"),
        ("scVI", "python", P + "scvi-tools"),
        ("CellTypist", "celltypist", P + "celltypist"),
        ("Scrublet", "python", P + "scrublet"),
    ],
    "Proteomics": [
        ("MaxQuant", "maxquantcmd", "download from maxquant.org"),
        ("DIA-NN", "diann", "download from github.com/vdemichev/DiaNN"),
        ("MSstats", "Rscript", "R: BiocManager::install('MSstats')"),
        ("OpenMS", "OpenMSInfo", C + "openms"),
        ("FragPipe", "fragpipe", "download from github.com/Nesvilab/FragPipe"),
        ("Skyline", "SkylineCmd", "download from skyline.ms"),
    ],
    "HLA typing": [
        ("OptiType", "OptiTypePipeline.py", C + "optitype"),
        ("HLA-HD", "hlahd.sh", "academic download"),
    ],
    "Neoantigen": [
        ("NetMHCpan", "netMHCpan", "academic download"),
        ("MHCflurry", "mhcflurry-predict", P + "mhcflurry"),
        ("pVACseq", "pvacseq", P + "pvactools"),
        ("MixMHCpred", "MixMHCpred", "academic download"),
    ],
    "Clonality": [
        ("PyClone-VI", "pyclone-vi", P + "pyclone-vi"),
        ("SciClone", "Rscript", "R: devtools::install_github('genome/sciClone')"),
    ],
    "Integration": [
        ("MOFA+", "python", C + "mofapy2"),
        ("mixOmics", "Rscript", "R: BiocManager::install('mixOmics')"),
        ("SNF", "Rscript", "R: install.packages('SNFtool')"),
        ("ComBat (sva)", "Rscript", "R: BiocManager::install('sva')"),
    ],
    "ML": [
        ("NumPy", "python", P + "numpy"),
        ("scikit-learn", "python", P + "scikit-learn"),
        ("PyTorch", "python", P + "torch"),
        ("MLflow", "mlflow", P + "mlflow"),
        ("DVC", "dvc", P + "dvc"),
    ],
    "Knowledge": [
        ("NCBI E-utilities", "curl", "REST: eutils.ncbi.nlm.nih.gov"),
        ("ClinVar", "curl", "REST: via NCBI E-utilities"),
        ("COSMIC", "curl", "licensed download: cancer.sanger.ac.uk"),
        ("Ensembl REST", "curl", "REST: rest.ensembl.org"),
        ("UniProt", "curl", "REST: rest.uniprot.org"),
        ("Open Targets", "curl", "GraphQL: api.platform.opentargets.org"),
        ("cBioPortal", "curl", "REST: www.cbioportal.org/api"),
        ("GDC API", "curl", "REST: api.gdc.cancer.gov"),
        ("CIViC", "curl", "REST: civicdb.org/api"),
    ],
    "Workflow": [
        ("Nextflow", "nextflow", "curl -s get.nextflow.io | bash"),
        ("Snakemake", "snakemake", C + "snakemake"),
    ],
    "Container": [("Apptainer", "apptainer", "apt-get install apptainer")],
    "Environment": [("Micromamba", "micromamba", "curl -L micro.mamba.pm/install.sh | bash")],
    "Observability": [
        ("Seqera Platform", "tw", "download from seqera.io"),
        ("Prometheus", "prometheus", "apt-get install prometheus"),
    ],
    "Compute": [("Slurm", "sbatch", "apt-get install slurm-wlm")],
    "Reporting": [("matplotlib", "python", P + "matplotlib")],
    "Privacy": [("diffprivlib", "python", P + "diffprivlib")],
    "Structure": [("AlphaFold DB client", "curl", "REST: alphafold.ebi.ac.uk/api")],
    "Drug-gene": [("DGIdb", "curl", "REST: dgidb.org/api")],
    "Visualisation": [("IGV", "igv", C + "igv")],
}

# Interpreters/launchers that are on PATH on almost every system are not evidence that the
# *actual* bioinformatics tool is installed, so they never count as a detection.
_GENERIC_BINARIES = {"python", "Rscript", "curl", "docker"}


def all_tools() -> list[dict]:
    rows = []
    for dom, items in CATALOG.items():
        for name, binary, install in items:
            generic = binary in _GENERIC_BINARIES
            rows.append({
                "domain": dom, "name": name, "binary": binary, "install": install,
                "cli": not generic and not install.startswith(("REST", "GraphQL", "R:", "licensed")),
                "detected": (not generic) and shutil.which(binary) is not None,
            })
    return rows


def summary() -> dict:
    rows = all_tools()
    return {
        "n_tools": len(rows),
        "n_domains": len(CATALOG),
        "n_cli": sum(r["cli"] for r in rows),
        "n_detected": sum(r["detected"] for r in rows),
        "n_fallback": sum(not r["detected"] for r in rows),
        "per_domain": {d: len(v) for d, v in CATALOG.items()},
    }


def primary_detected(binaries: list[str]) -> str | None:
    """First real binary from a stage's tool chain that is on PATH (used to record engine provenance)."""
    for b in binaries:
        if b not in _GENERIC_BINARIES and shutil.which(b):
            return b
    return None


assert sum(len(v) for v in CATALOG.values()) == 105, "catalogue must hold 105 tools"
assert len(CATALOG) == 33, "catalogue must span 33 domains"
