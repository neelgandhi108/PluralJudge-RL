#!/usr/bin/env bash
set -euo pipefail
trap 'echo "===PLURALJUDGE_V2_FAILED=== exit=$?"' ERR

# Mirror output to Docker PID 1 stdout so Vast.ai request_logs captures live progress
if [ -w /proc/1/fd/1 ]; then
    exec > >(tee -a /proc/1/fd/1) 2>&1
fi

if [ -f /venv/main/bin/activate ]; then
    # shellcheck disable=SC1091
    source /venv/main/bin/activate
fi

echo "=== [VAST V2] PluralJudge-RL Baselines + Position/Personalization RL Bootstrap ==="
date
nvidia-smi || true
df -h /workspace || df -h /

WORKDIR="/workspace/PluralJudge-RL"
rm -rf "$WORKDIR"
git clone --depth 1 https://github.com/neelgandhi108/PluralJudge-RL.git "$WORKDIR"
cd "$WORKDIR"

echo "=== [VAST V2] Installing pinned ML stack ==="
pip install --no-cache-dir -q \
    "transformers>=4.51.0,<5.0.0" \
    "peft>=0.15.0" \
    "accelerate>=1.3.0" \
    "scipy" "numpy" "python-dotenv"

python3 -c "import torch, transformers, peft; print('Versions:', torch.__version__, transformers.__version__, peft.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo "=== [VAST V2] Running scripts/12_gpu_v2_pipeline.py ==="
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 -u scripts/12_gpu_v2_pipeline.py \
    --model "${PJ_MODEL:-Qwen/Qwen3-4B-Instruct-2507}" \
    --eval-limit "${PJ_EVAL_LIMIT:-200}" \
    --steps-bin "${PJ_STEPS_BIN:-40}" \
    --steps-dist "${PJ_STEPS_DIST:-35}" \
    --steps-pos "${PJ_STEPS_POS:-40}" \
    --steps-pers "${PJ_STEPS_PERS:-40}" \
    --num-generations "${PJ_NUM_GEN:-4}" \
    --max-completion-tokens "${PJ_MAX_COMP_TOKENS:-192}" \
    --eval-batch-size "${PJ_EVAL_BS:-24}" \
    --resume-from "${PJ_RESUME_FROM:-}" \
    --out-full results/gpu_v2_results.json \
    --out-summary results/gpu_v2_summary.json

cp results/gpu_v2_summary.json /workspace/gpu_v2_summary.json
gzip -c results/gpu_v2_results.json | base64 -w 0 > /workspace/gpu_v2_results.json.gz.b64
ls -lh /workspace/gpu_v2_summary.json /workspace/gpu_v2_results.json.gz.b64

echo "=== [VAST V2] Cleaning temporary caches & model weights ==="
rm -rf "$WORKDIR/outputs" ~/.cache/huggingface/hub /root/.cache/huggingface/hub || true
df -h /workspace || df -h /
echo "===PLURALJUDGE_V2_ALL_FINISHED==="
