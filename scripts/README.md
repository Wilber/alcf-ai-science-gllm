# Instructor Data & Model Staging Scripts

Run these scripts on an **ALCF Polaris login node** prior to the workshop to pre-stage all ENCODE genomics datasets and the `DNABERT-6` model weights onto `/eagle` so compute nodes can run without outbound internet access.

## Usage
```bash
bash scripts/stage_polaris_assets.sh /eagle/projects/<PROJECT_DIR>/gllm_workshop
```

After staging completes, update `ALCF_WORKSHOP_DIR` in `../env_polaris.sh` to match `/eagle/projects/<PROJECT_DIR>/gllm_workshop`.
