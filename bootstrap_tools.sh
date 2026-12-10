#!/usr/bin/env bash
# Installation plan for the ONCOPIPE tool catalogue (review before running). Generated from oncopipe/tools.py
set -euo pipefail


# --- Acquisition
conda install -c bioconda sra-tools   # SRA Toolkit (fasterq-dump)
# download from gdc.cancer.gov   # GDC client
pip install enaBrowserTools   # ENA browser tools
# download from IBM Aspera   # Aspera CLI

# --- QC
conda install -c bioconda fastp   # fastp
conda install -c bioconda fastqc   # FastQC
pip install multiqc   # MultiQC
conda install -c bioconda picard   # Picard
conda install -c bioconda qualimap   # Qualimap
conda install -c bioconda fastq-screen   # FastQ Screen

# --- Alignment
conda install -c bioconda bwa-mem2   # BWA-MEM2
conda install -c bioconda samtools   # samtools
conda install -c bioconda mosdepth   # mosdepth

# --- Somatic SNV/indel
conda install -c bioconda gatk4   # GATK4
conda install -c bioconda strelka   # Strelka2
conda install -c bioconda varscan   # VarScan2
conda install -c bioconda vardict   # VarDict
conda install -c bioconda lofreq   # LoFreq
conda install -c bioconda bcftools   # bcftools

# --- Annotation
conda install -c bioconda ensembl-vep   # Ensembl VEP
conda install -c bioconda snpeff   # SnpEff
# academic download   # ANNOVAR

# --- Signatures
pip install SigProfilerExtractor   # SigProfiler
# R: BiocManager::install('deconstructSigs')   # deconstructSigs

# --- CNV
conda install -c bioconda cnvkit   # CNVkit
# R: devtools::install_github('mskcc/facets')   # FACETS
# R: devtools::install_github('VanLoo-lab/ascat')   # ASCAT
# R: BiocManager::install('PureCN')   # PureCN

# --- Structural variants
conda install -c bioconda manta   # Manta
conda install -c bioconda delly   # DELLY
conda install -c bioconda gridss   # GRIDSS

# --- Fusion
conda install -c bioconda star-fusion   # STAR-Fusion
conda install -c bioconda arriba   # Arriba
conda install -c bioconda fusioncatcher   # FusionCatcher

# --- Methylation
conda install -c bioconda bismark   # Bismark
# R: BiocManager::install('sesame')   # SeSAMe
# R: BiocManager::install('minfi')   # minfi
# R: BiocManager::install('methylKit')   # methylKit
# R: BiocManager::install('DSS')   # DSS
# R: BiocManager::install('ChAMP')   # ChAMP

# --- Quantification
conda install -c bioconda salmon   # Salmon
conda install -c bioconda kallisto   # kallisto
conda install -c bioconda subread   # featureCounts
conda install -c bioconda rsem   # RSEM

# --- Expression / DE
conda install -c bioconda star   # STAR
# R: BiocManager::install('DESeq2')   # DESeq2
# R: BiocManager::install('edgeR')   # edgeR

# --- Immune deconvolution
# R: install.packages('estimate', repos='R-Forge')   # ESTIMATE
# docker pull cibersortx/fractions   # CIBERSORTx

# --- Pathway
# R: BiocManager::install('GSVA')   # GSVA / ssGSEA
# R: BiocManager::install('clusterProfiler')   # clusterProfiler

# --- Splicing
conda install -c bioconda rmats   # rMATS
pip install spliceai   # SpliceAI

# --- Single cell
# download from 10x Genomics   # Cell Ranger
pip install scanpy   # Scanpy
# R: install.packages('Seurat')   # Seurat
pip install harmonypy   # Harmony
conda install -c bioconda bioconductor-infercnv   # inferCNV
pip install scvi-tools   # scVI
pip install celltypist   # CellTypist
pip install scrublet   # Scrublet

# --- Proteomics
# download from maxquant.org   # MaxQuant
# download from github.com/vdemichev/DiaNN   # DIA-NN
# R: BiocManager::install('MSstats')   # MSstats
conda install -c bioconda openms   # OpenMS
# download from github.com/Nesvilab/FragPipe   # FragPipe
# download from skyline.ms   # Skyline

# --- HLA typing
conda install -c bioconda optitype   # OptiType
# academic download   # HLA-HD

# --- Neoantigen
# academic download   # NetMHCpan
pip install mhcflurry   # MHCflurry
pip install pvactools   # pVACseq
# academic download   # MixMHCpred

# --- Clonality
pip install pyclone-vi   # PyClone-VI
# R: devtools::install_github('genome/sciClone')   # SciClone

# --- Integration
conda install -c bioconda mofapy2   # MOFA+
# R: BiocManager::install('mixOmics')   # mixOmics
# R: install.packages('SNFtool')   # SNF
# R: BiocManager::install('sva')   # ComBat (sva)

# --- ML
pip install numpy   # NumPy
pip install scikit-learn   # scikit-learn
pip install torch   # PyTorch
pip install mlflow   # MLflow
pip install dvc   # DVC

# --- Knowledge
# REST: eutils.ncbi.nlm.nih.gov   # NCBI E-utilities
# REST: via NCBI E-utilities   # ClinVar
# licensed download: cancer.sanger.ac.uk   # COSMIC
# REST: rest.ensembl.org   # Ensembl REST
# REST: rest.uniprot.org   # UniProt
# GraphQL: api.platform.opentargets.org   # Open Targets
# REST: www.cbioportal.org/api   # cBioPortal
# REST: api.gdc.cancer.gov   # GDC API
# REST: civicdb.org/api   # CIViC

# --- Workflow
curl -s get.nextflow.io | bash   # Nextflow
conda install -c bioconda snakemake   # Snakemake

# --- Container
apt-get install apptainer   # Apptainer

# --- Environment
curl -L micro.mamba.pm/install.sh | bash   # Micromamba

# --- Observability
# download from seqera.io   # Seqera Platform
apt-get install prometheus   # Prometheus

# --- Compute
apt-get install slurm-wlm   # Slurm

# --- Reporting
pip install matplotlib   # matplotlib

# --- Privacy
pip install diffprivlib   # diffprivlib

# --- Structure
# REST: alphafold.ebi.ac.uk/api   # AlphaFold DB client

# --- Drug-gene
# REST: dgidb.org/api   # DGIdb

# --- Visualisation
conda install -c bioconda igv   # IGV
