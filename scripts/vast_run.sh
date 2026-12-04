#!/usr/bin/env bash
set -euo pipefail
trap 'echo "===PLURALJUDGE_FAILED=== exit=$?"' ERR

# Mirror output to Docker PID 1 stdout so Vast.ai request_logs captures live progress
if [ -w /proc/1/fd/1 ]; then
    exec > >(tee -a /proc/1/fd/1) 2>&1
fi

# Activate Vast.ai PyTorch venv if present
if [ -f /venv/main/bin/activate ]; then
    # shellcheck disable=SC1091
    source /venv/main/bin/activate
fi

echo "=== [VAST] PluralJudge-RL GPU Post-Training Bootstrap ==="
date
which python3 pip
nvidia-smi || true
df -h /workspace || df -h /

WORKDIR="/workspace/PluralJudge-RL"
rm -rf "$WORKDIR"
git clone --depth 1 https://github.com/neelgandhi108/PluralJudge-RL.git "$WORKDIR"
cd "$WORKDIR"

echo "=== [VAST] Installing pinned ML stack (transformers, trl, peft, datasets, accelerate) ==="
pip install --no-cache-dir -q \
    "transformers>=4.51.0,<5.0.0" \
    "trl>=0.16.0,<0.22.0" \
    "peft>=0.15.0" \
    "datasets>=3.0.0" \
    "accelerate>=1.3.0" \
    "scipy" "numpy" "python-dotenv"

python3 -c "import torch, transformers, trl, peft; print('Versions:', torch.__version__, transformers.__version__, trl.__version__, peft.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo "=== [VAST] Starting PluralJudge-RL GPU Ablation Pipeline ==="
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 -u scripts/09_gpu_ablation_pipeline.py \
    --model "${PJ_MODEL:-Qwen/Qwen3-4B-Instruct-2507}" \
    --train-limit "${PJ_TRAIN_LIMIT:-200}" \
    --eval-limit "${PJ_EVAL_LIMIT:-100}" \
    --grpo-steps "${PJ_GRPO_STEPS:-20}" \
    --sft-epochs "${PJ_SFT_EPOCHS:-2}" \
    --num-generations "${PJ_NUM_GEN:-4}" \
    --reuse-m0 "results/gpu_ablation_m0_m1_fair.json" \
    --cleanup-checkpoints \
    --out results/gpu_ablation_summary.json

echo "=== [VAST] Cleaning all temporary model caches & checkpoints ==="
rm -rf "$WORKDIR/outputs" ~/.cache/huggingface/hub /root/.cache/huggingface/hub || true
df -h /workspace || df -h /
echo "=== [VAST] ALL_FINISHED ==="
