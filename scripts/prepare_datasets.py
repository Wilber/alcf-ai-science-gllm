import os
import sys
import random
import pandas as pd

def read_clean_fasta(path, label):
    with open(path, "r", encoding="utf-8") as f:
        return [
            (line.strip(), label)
            for line in f
            if len(line.strip()) == 200 and set(line.strip()) <= set("ACGT")
        ]

def main():
    workshop_dir = sys.argv[1]
    raw_dir = os.path.join(workshop_dir, "raw_encode")
    k562_dir = os.path.join(workshop_dir, "ctcf_k562_example")
    test_csv = os.path.join(workshop_dir, "test_data", "ENCSR000AOO_external_ctcf_test.csv")

    # 1. Build K562 training dataset (seqs.txt + labels.txt)
    k562 = read_clean_fasta(os.path.join(raw_dir, "k562_pos.fa"), 1) + \
           read_clean_fasta(os.path.join(raw_dir, "k562_neg.fa"), 0)
    random.Random(42).shuffle(k562)

    with open(os.path.join(k562_dir, "seqs.txt"), "w", encoding="utf-8") as fs, \
         open(os.path.join(k562_dir, "labels.txt"), "w", encoding="utf-8") as fl:
        for seq, lbl in k562:
            fs.write(seq + "\n")
            fl.write(f"{lbl}\n")

    # 2. Build Primary Astrocyte external test CSV
    astro = read_clean_fasta(os.path.join(raw_dir, "astrocyte_pos.fa"), 1) + \
            read_clean_fasta(os.path.join(raw_dir, "astrocyte_neg.fa"), 0)
    random.Random(42).shuffle(astro)
    pd.DataFrame(astro, columns=["sequence", "label"]).to_csv(test_csv, index=False)

    print(f"K562 training set: {len(k562):,} sequences -> {k562_dir}")
    print(f"Astrocyte test set: {len(astro):,} sequences -> {test_csv}")

if __name__ == "__main__":
    main()
