# Conventions for all agents in this repo

- `interfaces.py` at the repo root is **FROZEN**. Never edit it. Code exactly to its
  contracts (docstring includes the decode-loop cache choreography and the results
  JSON schema). If you believe it has a bug, report back instead of editing.
- Python env: `.venv/bin/python`. Run tests with
  `.venv/bin/python -m pytest tests/ -q` (add `-m "not slow"` to skip weight-needing tests).
  If `.venv` is not ready yet, write code first and test when it appears (setup runs in
  background; check `setup_env.log` at repo root for progress).
- All sampling math on CPU float32 with an explicit `torch.Generator`. Model APIs return
  CPU float32 logits. Never hardcode "cuda" — use `spec_decode.device.get_device()`.
- Only create/modify the files assigned to you. Do not touch other blocks' files,
  `PLAN.md`, or git state (the orchestrator commits).
- No hardcoded benchmark numbers anywhere. Every reported figure must be read from
  `results/*.json` at render time.
- Model weights resolve through `huggingface_hub` (`snapshot_download` / `hf_hub_download`)
  which is cache-hit fast; never assume a local path exists. Registry of repo ids lives in
  `spec_decode/models/registry.py`.
- Style: plain Python 3.10+, type hints on public functions, docstrings that state tensor
  shapes/dtypes/devices. Match existing code idiom; comments only for non-obvious constraints.
