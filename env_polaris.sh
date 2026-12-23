#!/bin/bash
# Source this file on Polaris login or compute nodes before running notebooks or PBS jobs

module use /soft/modulefiles
module load conda
conda activate base

# Enable ALCF outbound proxy if needed
export http_proxy="http://proxy.alcf.anl.gov:3128"
export https_proxy="http://proxy.alcf.anl.gov:3128"

# Pre-staged ALCF Workshop Data & Model Paths on /eagle
export ALCF_WORKSHOP_DIR="${ALCF_WORKSHOP_DIR:-/eagle/projects/lighthouse-internal/gllm_workshop}"
export DNA_LLM_DATA="${ALCF_WORKSHOP_DIR}/ctcf_k562_example"
export DNA_LLM_TEST_CSV="${ALCF_WORKSHOP_DIR}/test_data/ENCSR000AOO_external_ctcf_test.csv"
export DNA_LLM_DNABERT="${ALCF_WORKSHOP_DIR}/models/DNA_bert_6"

# Register workshop Jupyter kernel if not already installed
if ! jupyter kernelspec list 2>/dev/null | grep -q "polaris-gllm"; then
    python -m ipykernel install --user --name polaris-gllm \
        --display-name "Polaris Python (gLLM Workshop)" \
        --env DNA_LLM_DATA "${DNA_LLM_DATA}" \
        --env DNA_LLM_TEST_CSV "${DNA_LLM_TEST_CSV}" \
        --env DNA_LLM_DNABERT "${DNA_LLM_DNABERT}"
fi
