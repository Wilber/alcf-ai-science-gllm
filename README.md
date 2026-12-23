# AI for Science on ALCF Polaris: Genome Language Models & Parallel Training

This repository contains hands-on training materials for the **ALCF AI for Science Training Series** on **Polaris**. Built for graduate students across scientific domains, these three modules use regulatory genomics (CTCF binding) as a case study to progress from sequence tokenization to multi-node Distributed Data Parallel (DDP) training.

## Repository Contents

* **`01a_tokenization_embeddings_transformer/`**: Foundations of LLMs for science—tokenization trade-offs, embeddings, glass-box inspection of `DNABERT-6`, self-attention heatmaps, and an optional appendix on BPE and protein tokenizers.
* **`01b_pretrained_gllms_finetuning/`**: Pretrained foundation models—MLM vs. causal pretraining, before/after fine-tuning benchmarks with `AdamW` and `bfloat16`, cross-cell generalization (`K562` to `Astrocytes`), and an optional appendix on synthetic DNA design.
* **`02_parallel_training_techniques/`**: Multi-node scaling on Polaris (2 nodes = 8 GPUs)—Data Parallelism (`DDP`) vs. Model Parallelism, batch/LR scaling math, PBS Pro (`qsub`) and `mpiexec` scripts, plus an optional appendix on Gradient Accumulation and `FSDP`.
* **`scripts/`**: Login-node helper scripts (`stage_polaris_assets.sh` and `prepare_datasets.py`) to pre-stage ENCODE datasets and `DNABERT-6` weights on `/eagle`.

## Quick Start on ALCF Polaris

1. **Clone into your `/eagle` project workspace:**
```bash
cd /eagle/projects/<PROJECT_DIR>/$USER
git clone https://github.com/Wilber/alcf-ai-science-gllm.git
cd alcf-ai-science-gllm
```

2. **Load the ALCF Conda environment and register the workshop kernel:**
```bash
source env_polaris.sh
```

3. **Launch JupyterLab on Polaris:**
   * Open [ALCF JupyterHub](https://jupyter.alcf.anl.gov), start a session on a Polaris compute node, and select **Polaris Python (gLLM Workshop)** for Modules `01A` and `01B`.
   * For **Module `02`**, set `#PBS -A <YOUR_ALCF_PROJECT>` in `02_parallel_training_techniques/submit_polaris_ddp.pbs` and submit via `qsub`.

## Instructor Pre-Workshop Setup

Run the staging script from a **Polaris login node** before the session so compute nodes can load all datasets and model weights offline from `/eagle`:
```bash
bash scripts/stage_polaris_assets.sh /eagle/projects/<PROJECT_DIR>/gllm_workshop
```

## Scientific Inspiration and Attribution

This curriculum is inspired by the genomic language modeling survey by Shu et al., published in [*Briefings in Bioinformatics* (Vol. 27, Issue 1, 2026, bbaf724)](https://academic.oup.com/bib/article/27/1/bbaf724/8426124), which outlines tokenization strategies, pretraining and fine-tuning workflows, evaluation metrics, and computational scaling for genome language models.

* **Datasets:** Human CTCF ChIP-seq peak datasets (`ENCSR000AKO` and `ENCSR000AOO`) from the ENCODE Consortium and the `hg38` reference assembly from UCSC.
* **Foundation Model:** `DNABERT-6` (`zhihan1996/DNA_bert_6`).
