#!/bin/bash
# Environment bootstrap: venv + deps + model weights. Idempotent.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/opt/anaconda3/bin/python3.12
V=.venv/bin
log(){ echo "[setup $(date +%H:%M:%S)] $*"; }

if [ ! -x "$V/python" ]; then
  log "creating venv with $PY"
  "$PY" -m venv .venv || { log "FATAL: venv creation failed"; exit 1; }
fi
"$V/pip" install -q -U pip wheel setuptools || exit 1

log "installing torch + core deps"
"$V/pip" install -q torch transformers huggingface_hub numpy scipy matplotlib click psutil pytest || exit 1

log "installing llama-cpp-python (prebuilt Metal wheel index first)"
if ! "$V/python" -c "import llama_cpp" 2>/dev/null; then
  "$V/pip" install -q llama-cpp-python \
      --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/metal \
   || { log "wheel index failed; building from source with pip-provided cmake"; \
        "$V/pip" install -q cmake ninja scikit-build-core && \
        CMAKE_ARGS="-DGGML_METAL=on" "$V/pip" install -q --no-cache-dir llama-cpp-python; } \
   || { log "FATAL: llama-cpp-python install failed (HF fp16 fallback target will be used)"; }
fi

log "editable install of spec-decode"
"$V/pip" install -q -e . || log "WARN: editable install failed (retry after code lands)"
# macOS: pip-written .pth files can carry UF_HIDDEN, and Python 3.12 site.py
# skips hidden .pth files -- which silently breaks the editable install.
chflags nohidden .venv/lib/python3.12/site-packages/*.pth 2>/dev/null || true

log "downloading model weights (cache-hit fast if present)"
"$V/python" - <<'EOF'
from huggingface_hub import snapshot_download, hf_hub_download
print("draft-hf:      ", snapshot_download("Qwen/Qwen2.5-0.5B-Instruct"))
print("target-gguf:   ", hf_hub_download("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"))
print("draft-gguf:    ", hf_hub_download("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf"))
print("target-hf-fb:  ", snapshot_download("Qwen/Qwen2.5-1.5B-Instruct"))
EOF
[ $? -ne 0 ] && log "WARN: weight download failed; will retry later"

log "sanity import"
"$V/python" -c "
import torch, transformers
print('torch', torch.__version__, '| mps available:', torch.backends.mps.is_available())
print('transformers', transformers.__version__)
try:
    import llama_cpp; print('llama_cpp', llama_cpp.__version__)
except Exception as e:
    print('llama_cpp NOT available:', e)
"
log "DONE"
