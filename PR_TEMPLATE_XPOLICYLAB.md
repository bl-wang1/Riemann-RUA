# XPolicyLab PR Submission Draft (`Riemann-RUA`)

Before opening the PR on `XPolicyLab/XPolicyLab`:
1. Copy [`policy/Riemann-RUA/`](policy/Riemann-RUA/) into `<XPolicyLab>/policy/Riemann-RUA/`.
2. Add `[Riemann-RUA](policy/Riemann-RUA/README.md)` to the 6-column **Integrated Policies** table (and increment the integrated policy count) in **both** `<XPolicyLab>/README.md` and `<XPolicyLab>/README_zh.md` (required in the same PR by `XPolicyLab/CONTRIBUTING.md`).
3. Register `"Riemann-RUA"` in `<XPolicyLab>/tests/test_adapter_deploy_loops.py::CUSTOM_LOOPS` (for `{"riemann_rua": "wait"}` keep-alive / single-env protocol).
4. Review the pasted Linux `EVAL_ENV_TYPE=debug` and `EVAL_ENV_TYPE=sim` verification logs below (`https://github.com/bl-wang1/Riemann-RUA` and `bolwang/Riemann-RUA-27B` @ `1274c2f9a678e8e8528a687b63132db5fcdd86d4` are both public).

---

**PR Title:**

```text
[policy] Riemann-RUA: add RoboDojo eval-only adapter (Riemann-RUA-27B)
```

**PR Description (paste into `.github/PULL_REQUEST_TEMPLATE.md`):**

```markdown
## Policy
- Name / paper / upstream repo: `Riemann-RUA` (`Riemann-RUA-27B`) / Paper: Pending / https://github.com/bl-wang1/Riemann-RUA (inference runtime vendored self-contained under `policy/Riemann-RUA/runtime/`)
- Supported: `bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=joint` (`eval_batch=false`)
- Training support: `eval-only` (training release ETA: TBD; frozen 27B weights publicly released at [`bolwang/Riemann-RUA-27B`](https://huggingface.co/bolwang/Riemann-RUA-27B))

## Components
- [x] `install.sh` (self-contained vendored `policy/Riemann-RUA/runtime/` install + official `XPolicyLab`, supports both `pip` and `uv pip`, documented in `policy/Riemann-RUA/README.md`)
- [x] `model.py` (+ `__init__.py`)
- [x] images: zero image decoding/encoding or channel swaps anywhere in `policy/Riemann-RUA/` (`model.py` consumes decoded RGB `uint8` arrays directly from XPolicyLab)
- [x] `deploy.yml` (all 10 standard keys incl. `protocol: ws` / `host` / `port`, `policy_name: Riemann-RUA` matches directory name; all extra keys documented in `policy/Riemann-RUA/README.md`)
- [x] `deploy.py` divergence explained in `policy/Riemann-RUA/README.md` (`{"riemann_rua": "wait"}` keep-alive polling during multi-second VLM turns; passive hold of last validated observed joint pose on early `finish()`; stdlib-only; calls only `TASK_ENV.is_episode_end()`, `TASK_ENV.get_obs()`, `TASK_ENV.take_action(action)`; sends `{}` to `trial_end`; `"Riemann-RUA"` registered in `tests/test_adapter_deploy_loops.py::CUSTOM_LOOPS`)
- [x] `eval.sh` + `setup_eval_policy_server.sh` + `setup_eval_env_client.sh`
- [x] `process_data.sh` / `train.sh` omitted — declared eval-only above and in `policy/Riemann-RUA/README.md`
- [x] `policy/Riemann-RUA/README.md` with install / data / train / eval / model assets / configuration / notes

## Testing
- [x] `git diff --check`, `bash -n policy/Riemann-RUA/*.sh`, `python -m py_compile policy/Riemann-RUA/model.py policy/Riemann-RUA/deploy.py` pass
- [x] decode/encode/channel-swap/parents grep on `policy/Riemann-RUA/`: zero hits
- [x] `EVAL_ENV_TYPE=debug` closed loop passes (plain + `DEBUG_OBS_ENCODED=1`, Linux):
  ```text
  # Plain RGB (ckpt_name=Riemann-RUA-27B):
  [SERVER] policy=Riemann-RUA, task=stack_bowls, ckpt=Riemann-RUA-27B, gpu=0, policy_server_port=52053
  [CONNECTED] websocket policy server connected: ws://localhost:52053
  ... (10 episodes x 20 steps) ...
  [TestEnv] Episode finished
  [MAIN] eval finished

  # Encoded RGB (DEBUG_OBS_ENCODED=1, slash-path ckpt_name):
  ... (10 episodes x 20 steps) ...
  [TestEnv] Action Step: 19 / 20 (step_limit)
  [TestEnv] Check Episode End: True
  [TestEnv] Episode finished
  [MAIN] eval finished
  ```
- [x] Simulator eval (`EVAL_ENV_TYPE=sim`):
  - Full Seed-0 local reference across 42 canonical tasks (2,100 episodes) recorded in `policy/Riemann-RUA/docs/summary.md` (**5-Dim Avg: 52.08% Strict SR / 61.09 Score**; **4-Dim w/o Open: 52.92% Strict SR / 61.99 Score**).
  - Post-integration XPolicyLab `EVAL_ENV_TYPE=sim` end-to-end sanity check (Linux, 4×RTX 5090 TP=4 local BF16 vLLM + 1×RTX 5090 Isaac Sim, `stack_bowls`, `seed=0`, `EVAL_NUM=1`):
  ```text
  sandbox: landlock ABI 1: files limited to 17 trees; seccomp: 48 instructions (6/6 escapes BLOCKED)
  [SERVER] Local vLLM server ready (dtype=bfloat16, max_pixels=327680, tp=4)
  ... 6 turns, 5 cells, 6 native 640x480 RGB frames, 0 runtime errors, deploy.py early-finish hold (step 413->800) ...
  [MAIN] eval finished
  [SERVER] Stopping local vLLM server -> clean exit (rc=0, 0 MiB VRAM retained)
  ```

## Checkpoint (required for leaderboard evaluation)
Download the public frozen `Riemann-RUA-27B` (BF16, ~51 GB) checkpoint from Hugging Face (`https://huggingface.co/bolwang/Riemann-RUA-27B`) via `policy/Riemann-RUA/download_checkpoint.sh`:

```bash
cd policy/Riemann-RUA
bash download_checkpoint.sh ./checkpoints/Riemann-RUA-27B
```

- Hugging Face Repo & Commit: [`bolwang/Riemann-RUA-27B`](https://huggingface.co/bolwang/Riemann-RUA-27B) @ `1274c2f9a678e8e8528a687b63132db5fcdd86d4` (Public)
- Serving requirements: BF16 `vLLM >= 0.19.0` on 1×80 GB (`TP=1`), 2×80 GB (`TP=2`), or 4×32 GB (`TP=4`) GPU with native `640×480` zero-downscaling (`--mm-processor-kwargs '{"min_pixels":65536,"max_pixels":327680}'`, handled automatically by `setup_eval_policy_server.sh`; details and SHA-256 manifest in `policy/Riemann-RUA/docs/riemann_rua_27b_serving.md`).

## Limitations / notes
- `eval_batch` must remain `false` (one coding-agent session runs per episode).
- Pure-RGB inference only (`depth: false`, `skills: false`, `ladder: false`, `local_seg: true`); single static uniform motion profile (`motion: v1`).
- Full RoboDojo compliance disclosure and evaluation tables live in `policy/Riemann-RUA/docs/submission_compliance.md` and `policy/Riemann-RUA/docs/summary.md`.
```
