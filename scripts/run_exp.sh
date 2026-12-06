#!/usr/bin/env bash

set -euo pipefail
export PYTHONPATH=.
export WANDB_CONSOLE="${WANDB_CONSOLE:-off}"
export TQDM_DISABLE=True

mkdir -p logs results/pctf_nocontract
LOG="logs/nov21_$(date +%Y%m%d-%H%M%S).log"
printf 'Experiment log: %s\n' "$LOG"
exec >> "$LOG" 2>&1

{
  echo "=== 1/4  latent-noise, paper models: dry-run, then real run ==="
  NOISE=(--noise-space latent --sigmas 0.01,0.05,0.1,0.3,0.5,1.0
         --models vae-our-nl,vae-standard,vae-1d-pixelwise,vae-3d-spatio-spectral
         --datasets IIRS,AVIRIS,CRIMS --out-dir results/final_latent_noise)
  python inference/inference_final.py "${NOISE[@]}" --dry-run
  python inference/inference_final.py "${NOISE[@]}"

  echo "=== 2/4  diagnostic: OLD Exp 4/5 checkpoints, contraction OFF (no retraining) ==="
  for DS in IIRS AVIRIS CRIMS; do
    for M in vae-fusion-constrained vae-fusion-uncertainty; do
      for S in 67 69; do
        python inference/inference.py --model "$M" --dataset "$DS" --seed "$S" --ckpt-dir model \
          --set pctf_contract=False --out-json "results/pctf_nocontract/${DS}__${M}_s${S}.json"
      done
    done
  done

  echo "=== 3/4  rerun Exp 3/4/5 with the fixes (separate dirs, patience 10) ==="
  PCTF=(--models vae-fusion-sam-penalty,vae-fusion-constrained,vae-fusion-uncertainty
        --datasets IIRS,AVIRIS,CRIMS --patience 10 --ckpt-dir model_pctf_v2 --out-dir results_pctf_v2)
  bash scripts/retrain.sh "${PCTF[@]}" --dry-run
  bash scripts/retrain.sh "${PCTF[@]}"

  echo "=== 4/4  latent-noise for the rerun checkpoints ==="
  python inference/inference_final.py --noise-space latent --sigmas 0.01,0.05,0.1,0.3,0.5,1.0 \
    --ckpt-dir model_pctf_v2 --models vae-fusion-sam-penalty,vae-fusion-constrained,vae-fusion-uncertainty \
    --datasets IIRS,AVIRIS,CRIMS --out-dir results/final_latent_noise_pctf_v2
  echo "=== ALL DONE ==="
}
