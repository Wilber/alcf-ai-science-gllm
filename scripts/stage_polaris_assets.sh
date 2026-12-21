#!/bin/bash
set -e

if [ -z "$1" ]; then
    echo "Usage: bash scripts/stage_polaris_assets.sh /eagle/projects/<PROJECT_DIR>/gllm_workshop"
    exit 1
fi

WORKSHOP_DIR="$1"
RAW="${WORKSHOP_DIR}/raw_encode"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "${RAW}" "${WORKSHOP_DIR}/ctcf_k562_example" "${WORKSHOP_DIR}/test_data" "${WORKSHOP_DIR}/models"

module use /soft/modulefiles
module load conda
conda activate base

pip install --user -q pyfaidx huggingface_hub pandas
if ! command -v bedtools &> /dev/null; then
    conda install -y -c bioconda bedtools
fi

echo "=== 1/4: Downloading ENCODE BED peaks and hg38 genome ==="
cd "${RAW}"
ENCODE_BASE="https://encodeproject.org"
wget -nc "${ENCODE_BASE}/ENCFF519CXF/@@download/ENCFF519CXF.bed.gz"
wget -nc "${ENCODE_BASE}/ENCFF450EVR/@@download/ENCFF450EVR.bed.gz"
wget -nc "${ENCODE_BASE}/ENCFF356LFX/@@download/ENCFF356LFX.bed.gz"
wget -nc "https://ucsc.edu"

gunzip -kf hg38.fa.gz
python3 -c "import pyfaidx; pyfaidx.Fasta('hg38.fa')"
cut -f1,2 hg38.fa.fai | grep -E '^chr([0-9]+|X|Y)\s' > hg38.chrom.sizes

echo "=== 2/4: Extracting 200-bp DNA windows with bedtools ==="
extract_windows() {
    local PEAKS_GZ="$1"
    local PREFIX="$2"
    local N_SAMPLES="$3"

    zcat "${PEAKS_GZ}" | grep -E '^chr([0-9]+|X|Y)\s' | \
        awk 'BEGIN{OFS="\t"} {mid=int(($2+$3)/2); if(mid>100) print $1, mid-100, mid+100}' | \
        bedtools intersect -v -a stdin -b "${RAW}/ENCFF356LFX.bed.gz" | \
        shuf --random-source=<(yes 42) | head -n "${N_SAMPLES}" > "${RAW}/${PREFIX}_pos.bed"

    cat "${PEAKS_GZ}" "${RAW}/ENCFF356LFX.bed.gz" > "${RAW}/${PREFIX}_exclude.bed.gz"
    bedtools random -l 200 -n $((N_SAMPLES * 2)) -seed 42 -g "${RAW}/hg38.chrom.sizes" | \
        bedtools intersect -v -a stdin -b "${RAW}/${PREFIX}_exclude.bed.gz" | \
        head -n "${N_SAMPLES}" | cut -f1-3 > "${RAW}/${PREFIX}_neg.bed"

    bedtools getfasta -fi "${RAW}/hg38.fa" -bed "${RAW}/${PREFIX}_pos.bed" -tab | cut -f2 | tr 'a-z' 'A-Z' > "${RAW}/${PREFIX}_pos.fa"
    bedtools getfasta -fi "${RAW}/hg38.fa" -bed "${RAW}/${PREFIX}_neg.bed" -tab | cut -f2 | tr 'a-z' 'A-Z' > "${RAW}/${PREFIX}_neg.fa"
}

extract_windows "${RAW}/ENCFF519CXF.bed.gz" "k562" 10000
extract_windows "${RAW}/ENCFF450EVR.bed.gz" "astrocyte" 2500

echo "=== 3/4: Formatting K562 seqs/labels and Astrocyte test CSV ==="
python3 "${SCRIPT_DIR}/prepare_datasets.py" "${WORKSHOP_DIR}"

echo "=== 4/4: Pre-staging DNABERT-6 checkpoint and setting permissions ==="
python3 -c '
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id="zhihan1996/DNA_bert_6", local_dir=sys.argv[1], local_dir_use_symlinks=False)
' "${WORKSHOP_DIR}/models/DNA_bert_6"

chmod -R a+rX "${WORKSHOP_DIR}"
echo "All workshop assets staged successfully at: ${WORKSHOP_DIR}"
