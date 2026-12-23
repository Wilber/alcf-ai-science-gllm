import os
import sys
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE_DIR = os.environ.get("ALCF_WORKSHOP_DIR", "/eagle/projects/lighthouse-internal/gllm_workshop")
DATA_DIR = os.environ.get("DNA_LLM_DATA", os.path.join(BASE_DIR, "ctcf_k562_example"))
TEST_CSV = os.environ.get("DNA_LLM_TEST_CSV", os.path.join(BASE_DIR, "test_data", "ENCSR000AOO_external_ctcf_test.csv"))
MODEL_DIR = os.environ.get("DNA_LLM_DNABERT", os.path.join(BASE_DIR, "models", "DNA_bert_6"))

print("=== ALCF Polaris Workshop Environment Check ===")
assert torch.cuda.is_available(), "CUDA GPU not detected! Are you on a Polaris compute node?"
print(f"[OK] GPU Detected: {torch.cuda.get_device_name(0)} (Count: {torch.cuda.device_count()})")
print(f"[OK] BF16 Supported: {torch.cuda.is_bf16_supported()}")

# 1. Verify K562 training dataset
seq_path = os.path.join(DATA_DIR, "seqs.txt")
lbl_path = os.path.join(DATA_DIR, "labels.txt")
with open(seq_path) as fs, open(lbl_path) as fl:
    seqs = [l.strip() for l in fs if l.strip()]
    lbls = [int(l.strip()) for l in fl if l.strip()]
assert len(seqs) == len(lbls) and len(seqs) > 0, "K562 dataset empty or mismatched!"
print(f"[OK] K562 Dataset: {len(seqs):,} sequences loaded from {DATA_DIR}")

# 2. Verify Astrocyte external test CSV
ext_df = pd.read_csv(TEST_CSV)
assert {"sequence", "label"}.issubset(ext_df.columns) and len(ext_df) > 0, "Astrocyte CSV invalid!"
print(f"[OK] Astrocyte CSV: {len(ext_df):,} sequences loaded from {TEST_CSV}")

# 3. Verify offline DNABERT-6 loading & BF16 forward pass
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR, num_labels=2, local_files_only=True
).cuda().eval()

sample_6mers = " ".join([seqs[0][i:i+6] for i in range(len(seqs[0]) - 5)])
inputs = tokenizer(sample_6mers, return_tensors="pt").to("cuda")
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
    logits = model(**inputs).logits
print(f"[OK] DNABERT-6 Offline Load & BF16 Forward Pass: logits shape {tuple(logits.shape)}")
print("\nALL CHECKS PASSED! Polaris compute node is ready for the workshop.")
