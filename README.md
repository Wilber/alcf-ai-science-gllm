# AI for Science on ALCF Polaris: Genome Language Models & Parallel Training

This repository provides hands-on teaching materials for the **ALCF AI for Science Training Series** on **Polaris**. Designed for graduate researchers across scientific disciplines, these three modules use human regulatory genomics (CTCF transcription-factor binding) as a concrete case study to move from raw sequence tokenization to multi-node Distributed Data Parallel (DDP) training.

*(Adapted and refactored for ALCF Polaris from [joserico00/Intro-to-HPC-Bootcamp-Teaching-Students-to-Leverage-LLMs-for-Regulatory-Genomics-on-HPC](https://github.com).)*

## Repository Structure & Curriculum

| Folder | Module / Purpose | Core Topics & Hands-On Activities | Optional Appendix |
| :--- | :--- | :--- | :--- |
| **`01a_tokenization_embeddings_transformer/`** | **Intro to LLMs I: Foundations** | Scientific tokenization ($O(L^2)$ attention cost vs. vocabulary size), learned & positional embeddings, glass-box inspection of `DNABERT-6`, self-attention visualization | **Other Scientific Tokenizers:** Runnable Byte-Pair Encoding (`DNABERT-2` style) & protein amino-acid (`ESM-2` style) tokenizers |
| **`01b_pretrained_gllms_finetuning/`** | **Intro to LLMs II: Pretrained Models** | Masked Language Modeling vs. Causal LLMs, before-vs-after fine-tuning baseline, `AdamW` & `bfloat16` on Polaris A100s, cross-cell generalization (`K562` $\rightarrow$ `Astrocytes`) | **Generative Genomics:** *In silico* directed evolution to design synthetic CTCF-binding DNA sequences |
| **`02_parallel_training_techniques/`** | **Parallel Training Techniques** | Multi-node training mechanics (2 Polaris nodes = 8 GPUs), Data Parallelism (`DDP`) vs. Model Parallelism, global batch & LR scaling, PBS Pro (`qsub`) & `mpiexec` | **Alternative Scaling Strategies:** Gradient Accumulation and PyTorch `FSDP` code patterns for large gLLMs |
| **`scripts/`** | **Instructor Staging Tools** | Login-node scripts (`stage_polaris_assets.sh`, `prepare_datasets.py`) to pre-stage ENCODE datasets and `DNABERT-6` weights onto `/eagle` | — |

## Quick Start for Workshop Attendees (ALCF Polaris)

1. **Clone the repository into your `/eagle` project workspace** (recommended over `/home` for fast I/O):
   ```bash
   cd /eagle/projects/<PROJECT_DIR>/\$USER
   git clone https://github.com
   cd alcf-ai-science-gllm
   ```

2. **Load the ALCF Conda environment and register the workshop Jupyter kernel:**
   ```bash
   source env_polaris.sh
   ```

3. **Launch JupyterLab on Polaris:**
   * Open [ALCF JupyterHub](https://anl.gov), start a session on a Polaris compute node, and select the **`Polaris Python (gLLM Workshop)`** kernel inside Modules `01A` and `01B`.
   * For **Module `02`**, edit `#PBS -A <YOUR_ALCF_PROJECT>` in `02_parallel_training_techniques/submit_polaris_ddp.pbs` and submit your 2-node scaling job via `qsub`.

## Instructor Pre-Workshop Setup

Before the session, run the staging script from a **Polaris login node** so compute nodes can load all datasets and `DNABERT-6` checkpoints offline from `/eagle`:
```bash
bash scripts/stage_polaris_assets.sh /eagle/projects/<PROJECT_DIR>/gllm_workshop
```
See [`scripts/README.md`](scripts/README.md) for details.
