# Riemann-RUA (RoboDojo — Eval-Only Inference Release)

An eval-only **Pure-RGB Coding-as-Policy** inference harness packaged as a **self-contained XPolicyLab policy adapter** under [`policy/Riemann-RUA/`](policy/Riemann-RUA/) for **RoboDojo**, configured for a single frozen **Riemann-RUA-27B** vision-language model served via `vLLM`.

- **Self-Contained XPolicyLab PR Adapter**: Everything required to run and audit the policy — entrypoints (`model.py`, `deploy.py`, `deploy.yml`, `eval.sh`, `install.sh`, `download_checkpoint.sh`), the vendored `Riemann-RUA` inference package (`policy/Riemann-RUA/runtime/`), and compliance/serving/evaluation documentation (`policy/Riemann-RUA/docs/`) — lives inside [`policy/Riemann-RUA/`](policy/Riemann-RUA/). Copying `policy/Riemann-RUA/` directly into `<XPolicyLab>/policy/Riemann-RUA/` works standalone with zero external clone of this repository.
- **Eval-Only Inference Scope**: This repository contains strictly the RoboDojo inference runtime, isolated pure-RGB control/perception stack, and XPolicyLab adapter — with zero training pipelines, zero oracle hooks, zero per-task skills or scoring ladders, and zero scripted replay modes.
- **Pure-RGB Native Resolution (`640×480`)**: Operates strictly on RGB observations (`depth=False`, `skills=False`, `ladder=False`, `local_seg=True`) with native zero-downscaling `vLLM` vision settings (`min_pixels=65536`, `max_pixels=327680`) and static ARX X5 URDF kinematics/camera models.
- **Strict XPolicyLab Boundary**: [`policy/Riemann-RUA/deploy.py`](policy/Riemann-RUA/deploy.py) is stdlib-only, calls **only** `TASK_ENV.is_episode_end()`, `TASK_ENV.get_obs()`, and `TASK_ENV.take_action(action)`, sends `{}` to `trial_end`, and passively holds the last observed joint pose on early finish.

---

## 1. Repository Layout

| Path | Responsibility |
| :--- | :--- |
| [`policy/Riemann-RUA/`](policy/Riemann-RUA/) | Self-contained XPolicyLab policy adapter (`model.py`, `deploy.py`, `deploy.yml`, `eval.sh`, `setup_eval_policy_server.sh`, `setup_eval_env_client.sh`, `install.sh`, `download_checkpoint.sh`, `README.md`) — drop directly into `<XPolicyLab>/policy/Riemann-RUA/` |
| [`policy/Riemann-RUA/runtime/src/riemann_rua/`](policy/Riemann-RUA/runtime/src/riemann_rua/) | Vendored eval-only inference package: isolated `adapters/robodojo/clean/` (pure-RGB driver, uniform-speed IK, host, proxy, local RGB segmenter, multi-view geometry scene, strict `parse_obs`), `adapters/robodojo/xpl/` (`PolicyHost`, `Bridge`, `RoboDojoSession`), `core/` (agent loop, bounded context/image projection, Landlock/seccomp sandbox `Kernel`/`Worker`, OpenAI VLM client), `harness/` (episode assembly, task card, budgets, stagnation guard, telemetry), and `robot/` (static ARX X5 URDF `X5A.urdf`/`robot_model.npz`, rig/FK/camera/geometry helpers) |
| [`policy/Riemann-RUA/runtime/prompts/robodojo/`](policy/Riemann-RUA/runtime/prompts/robodojo/) | Single static 6-part RoboDojo system prompt shared identically across all tasks (SHA-256 `53d8f65e174e1722...`) |
| [`policy/Riemann-RUA/docs/`](policy/Riemann-RUA/docs/) | Compliance disclosure, 27B `vLLM` serving guide, Seed-0 evaluation summary, development log, and XPolicyLab runbook |
| [`configs/model.example.json`](configs/model.example.json) | Sanitized `Riemann-RUA-27B` OpenAI-compatible client configuration template |
| [`tests/`](tests/) | Compliance, isolation, standalone-copy PR simulation, sandbox, context-projection, and runtime unit tests |

---

## 2. Quickstart (Submit or Run Inside Official `XPolicyLab`)

### 2.1 Copy the Self-Contained Adapter into `XPolicyLab` & Install

```bash
cp -r policy/Riemann-RUA <XPolicyLab>/policy/Riemann-RUA
conda activate <policy_conda_env>
cd <XPolicyLab>/policy/Riemann-RUA
bash install.sh
# Optionally pass INSTALL_VLLM=1 to install vllm>=0.19.0 for local serving
```

### 2.2 Download the Frozen `Riemann-RUA-27B` Checkpoint

```bash
cd <XPolicyLab>/policy/Riemann-RUA
bash download_checkpoint.sh ./checkpoints/Riemann-RUA-27B
# Downloads public repo bolwang/Riemann-RUA-27B (override via arg 2 or HF_REPO_ID)
```

### 2.3 Verify with XPolicyLab Debug Mode (No Simulator or GPU Required)

```bash
cd <XPolicyLab>/policy/Riemann-RUA
EVAL_ENV_TYPE=debug bash eval.sh \
  RoboDojo stack_bowls eval arx_x5 joint 0 0 0 <policy_conda_env> <eval_env_conda_env>

EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh \
  RoboDojo stack_bowls eval arx_x5 joint 0 0 0 <policy_conda_env> <eval_env_conda_env>
```

### 2.4 Run RoboDojo Simulation (`EVAL_ENV_TYPE=sim`)

- **Auto-launched local `vLLM` (1×80 GB GPU `TP=1`, or pass `0,1` for `TP=2`)**:

```bash
cd <XPolicyLab>/policy/Riemann-RUA
EVAL_ENV_TYPE=sim bash eval.sh \
  RoboDojo stack_bowls ./checkpoints/Riemann-RUA-27B arx_x5 joint 0 0 1 <policy_conda_env> <eval_env_conda_env>
```

- **External `vLLM` server override** (see [`policy/Riemann-RUA/docs/riemann_rua_27b_serving.md`](policy/Riemann-RUA/docs/riemann_rua_27b_serving.md) for standalone launch flags):

```bash
export RIEMANN_RUA_API_BASE="http://127.0.0.1:18380/v1"
export RIEMANN_RUA_MODEL="Riemann-RUA-27B"
cd <XPolicyLab>/policy/Riemann-RUA
EVAL_ENV_TYPE=sim bash eval.sh \
  RoboDojo stack_bowls eval arx_x5 joint 0 0 0 <policy_conda_env> <eval_env_conda_env>
```

---

## 3. RoboDojo Seed-0 Evaluation Summary (`Riemann-RUA-27B`, 2,100 Episodes)

Evaluated with a single frozen **`Riemann-RUA-27B`** checkpoint across all **42 canonical RoboDojo tasks** (`54` runnable configs, **2,100 Seed-0 episodes**, `2,085 / 2,100` valid, `50 / 54` non-zero) in pure-RGB mode (`depth=False`, `skills=False`, `ladder=False`, native `640×480` `max_pixels=327680`, `temperature=0.0`, `max_tokens=24576`, `max_turns=80`, `budget_s=1800s`). Full per-task tables and Generalization Standard vs. Random breakdown are in [`policy/Riemann-RUA/docs/summary.md`](policy/Riemann-RUA/docs/summary.md).

| Capability Dimension | Canonical Tasks | Seed-0 Strict SR (%) | Seed-0 Strict Score |
| :--- | :---: | ---: | ---: |
| **Generalization** (Standard + Random) | `12` | `43.17` | `50.52` |
| **Precision** | `8` | `67.00` | `73.88` |
| **Long-Horizon** | `8` | `34.50` | `54.72` |
| **Memory** | `6` | `67.00` | `68.82` |
| **Open** | `8` | `48.75` | `57.52` |
| **Overall — 5-Dim Average** | **`42`** | **`52.08`** | **`61.09`** |
| **4-Dim Average (w/o Open)** | `34` | `52.92` | `61.99` |

*Generalization split (12 tasks × 25 episodes each): Standard `48.67%` SR / `57.67` Score; Random `37.67%` SR / `43.38` Score.*

---

## 4. Documentation & Compliance

- **XPolicyLab Policy Adapter**: [`policy/Riemann-RUA/README.md`](policy/Riemann-RUA/README.md) · [`policy/Riemann-RUA/docs/robodojo-xpolicylab.md`](policy/Riemann-RUA/docs/robodojo-xpolicylab.md)
- **RoboDojo Compliance Disclosure**: [`policy/Riemann-RUA/docs/submission_compliance.md`](policy/Riemann-RUA/docs/submission_compliance.md)
- **`Riemann-RUA-27B` `vLLM` Serving Guide**: [`policy/Riemann-RUA/docs/riemann_rua_27b_serving.md`](policy/Riemann-RUA/docs/riemann_rua_27b_serving.md)
- **Full Seed-0 Evaluation Tables (42 Tasks)**: [`policy/Riemann-RUA/docs/summary.md`](policy/Riemann-RUA/docs/summary.md)
- **Public Development & Compliance Log**: [`policy/Riemann-RUA/docs/development_log.md`](policy/Riemann-RUA/docs/development_log.md)
- **XPolicyLab PR Submission Draft**: [`PR_TEMPLATE_XPOLICYLAB.md`](PR_TEMPLATE_XPOLICYLAB.md)

---

## 5. Static Verification & Testing

```bash
# Static readiness check (prompts, clean pure-RGB proxy, XPolicyLab adapter imports)
PYTHONPATH=policy/Riemann-RUA/runtime/src python -m riemann_rua.cli check

# Shell syntax and Python bytecode checks
bash -n policy/Riemann-RUA/*.sh
python -m py_compile policy/Riemann-RUA/model.py policy/Riemann-RUA/deploy.py

# Unit, compliance, isolation, standalone-copy PR simulation, and runtime regression tests
PYTHONPATH=policy/Riemann-RUA/runtime/src pytest -v
```
