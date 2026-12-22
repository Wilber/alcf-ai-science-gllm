# Instructor Guide: ALCF AI for Science — gLLMs & Parallel Training on Polaris

This 1-page guide outlines pre-workshop verification, recommended 90-minute session pacing, live discussion prompts for interdisciplinary graduate students, and rapid troubleshooting on **ALCF Polaris**.

---

## 1. Pre-Workshop Checklist (24 Hours Prior)

1. **Stage Shared Assets on `/eagle` (Login Node):**
   Run the staging script so compute nodes can load all data and weights offline:

       bash scripts/stage_polaris_assets.sh /eagle/projects/<PROJECT_DIR>/gllm_workshop

2. **Verify Shared Permissions & `env_polaris.sh`:**
   Confirm `ALCF_WORKSHOP_DIR` in `env_polaris.sh` matches your `/eagle` directory and test read access (`chmod -R a+rX`).
3. **Confirm Polaris Reservation / Queue Settings:**
   Check the active workshop reservation queue (`qstat -Q`). Update `#PBS -q` in `02_parallel_training_techniques/submit_polaris_ddp.pbs` (default is `debug-scaling` for 1–2 node tests).

---

## 2. Recommended Session Pacing (90 Minutes per Module)

| Module | Time Block | Activity | Key Teaching Objective |
| :--- | :--- | :--- | :--- |
| **01A: Foundations** | `00–15 min` | Concept Intro & Polaris Kernel Setup | Frame Transformers as general scientific sequence engines; run `source env_polaris.sh`. |
| *(Interactive 1 GPU)* | `15–40 min` | Parts 1–2: Dataset & Tokenization | Demonstrate the $O(L^2)$ attention cost vs. vocabulary size trade-off across 6-mers. |
| | `40–70 min` | Parts 3–4: Glass-Box `DNABERT-6` | Inspect `768-D` embeddings, positional vectors, and the 12-head attention heatmap. |
| | `70–90 min` | Q&A + Optional Appendix | Walk through the runnable BPE (`DNABERT-2`) and protein (`ESM-2`) tokenizer demos. |
| **01B: Fine-Tuning** | `00–15 min` | MLM vs. Causal Pretraining | Contrast bidirectional encoders (`DNABERT-6`, `ESM-2`) with autoregressive models (`Evo`). |
| *(Interactive 1 GPU)* | `15–35 min` | Parts 1–2: Zero-Training Baseline | Run inference *before* training to show ~0.50 AUROC from the random classification head. |
| | `35–65 min` | Parts 3–4: BF16 Training & Astrocytes | Fine-tune with `AdamW` (`lr=3e-5`) and evaluate cross-cell generalization (`K562 -> Astrocytes`). |
| | `65–90 min` | Q&A + Synthetic DNA Appendix | Discuss AUROC vs. AUPRC and run the *in silico* directed evolution sequence design demo. |
| **02: Parallelism** | `00–25 min` | Multi-Node Concepts & Mermaid Guide | Contrast Data Parallelism (`DDP`) vs. Model Parallelism using the visual decision matrix. |
| *(Batch 2 Nodes)* | `25–50 min` | Parts 1–2: Memory Math & `train_ddp.py` | Review global batch size (`32 x 8 = 256`), linear LR scaling, and the 5 DDP code additions. |
| | `50–75 min` | Part 3: 2-Node PBS Scaling Runs | Submit 1-node (4 GPU) vs. 2-node (8 GPU) jobs via `qsub` and compare `Throughput (seq/s)`. |
| | `75–90 min` | Q&A + Alternative Scaling Appendix | Discuss Gradient Accumulation and `FSDP` for 7B–70B+ foundation models. |

---

## 3. Live Discussion & Q&A Prompts

* **Module 01A (Tokenization):** *"In your own research domain (molecules, climate time series, spectra, or proteins), what would happen if your tokenizer split a functional motif across two separate tokens?"*
* **Module 01B (Generalization):** *"Why did we test our K562-trained model on Primary Astrocytes instead of simply holding out 20% of the K562 dataset?"* (Highlights experimental batch effects vs. true physical/biological mechanism.)
* **Module 02 (Scaling):** *"When we double our resources from 1 node (4 GPUs) to 2 nodes (8 GPUs), why is our speedup typically 1.8x–1.9x rather than a perfect 2.0x?"* (Introduces inter-node `All-Reduce` gradient communication overhead.)

---

## 4. Quick Troubleshooting During Live Labs

* **Kernel missing in ALCF JupyterHub:** Have the student run `source env_polaris.sh` in a login terminal and refresh the JupyterLab browser tab.
* **Hugging Face `OSError` / offline error:** Verify `local_files_only=True` is set and `DNA_LLM_DNABERT` points to `/eagle/projects/<PROJECT_DIR>/gllm_workshop/models/DNA_bert_6`.
* **`qsub` rejected (`Account not valid`):** Remind students to replace `<YOUR_ALCF_PROJECT>` on line 2 of `submit_polaris_ddp.pbs` with the workshop allocation code.
