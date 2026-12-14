"""Compliance, isolation, standalone PR-packaging, and 27B serving tests for the eval-only RoboDojo XPolicyLab branch."""
from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from riemann_rua.adapters.robodojo.clean import ik as clean_ik
from riemann_rua.adapters.robodojo.clean.state import parse_obs as clean_parse_obs
from riemann_rua.harness import prompts as cards
from riemann_rua.resources import RESOURCE_ROOT

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = REPO_ROOT / "policy" / "Riemann-RUA"
RUNTIME_DIR = POLICY_DIR / "runtime"
SRC_DIR = RUNTIME_DIR / "src"
CLEAN_DIR = SRC_DIR / "riemann_rua" / "adapters" / "robodojo" / "clean"
XPL_DIR = SRC_DIR / "riemann_rua" / "adapters" / "robodojo" / "xpl"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_obs(*, detailed: str | None = None, inject_privileged: bool = False) -> dict:
    obs: dict = {
        "instruction": "Move the object to the target zone.",
        "state": {
            "left_arm_joint_state": [0.0] * 6,
            "left_ee_pose": [-0.3, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0],
            "left_ee_joint_state": [1.0],
            "right_arm_joint_state": [0.0] * 6,
            "right_ee_pose": [0.3, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0],
            "right_ee_joint_state": [1.0],
        },
        "vision": {
            "cam_head": {"color": np.zeros((16, 16, 3), dtype=np.uint8)},
            "cam_left_wrist": {"color": np.zeros((16, 16, 3), dtype=np.uint8)},
            "cam_right_wrist": {"color": np.zeros((16, 16, 3), dtype=np.uint8)},
        },
    }
    if detailed is not None:
        obs["extra_info"] = {"detailed_instruction": detailed}
    if inject_privileged:
        obs["additional_info"] = {"Riemann-RUA": {"task_name": "deposit_coin", "step_limit": 300, "success": True}}
        obs["task_name"] = "deposit_coin"
        obs["step_limit"] = 300
        obs["eval_seed"] = 7
        obs["layout"] = 3
        obs["success"] = True
        obs["score"] = 100.0
    return obs


class RoboDojoXPLSubmissionTest(unittest.TestCase):
    def test_eval_only_branch_pruned_of_training_and_oracle_files(self) -> None:
        self.assertEqual(Path(RESOURCE_ROOT).resolve(), RUNTIME_DIR.resolve())
        self.assertEqual(
            [p.name for p in sorted((REPO_ROOT / "policy").iterdir()) if p.is_dir()],
            ["Riemann-RUA"],
            "Repository policy/ directory must contain only Riemann-RUA",
        )
        self.assertEqual(
            [p.name for p in sorted(SRC_DIR.iterdir()) if p.is_dir() and not p.name.endswith(".egg-info")],
            ["riemann_rua"],
            "Vendored runtime/src must contain only the riemann_rua package",
        )
        for removed in (
            REPO_ROOT / "projects",
            REPO_ROOT / "src",
            REPO_ROOT / "docs",
            REPO_ROOT / "prompts",
            REPO_ROOT / "skills",
            SRC_DIR / "riemann_rua/core/memory",
            SRC_DIR / "riemann_rua/adapters/robodojo/backend.py",
            SRC_DIR / "riemann_rua/adapters/robodojo/xpl/boot.py",
            SRC_DIR / "riemann_rua/adapters/robodojo/xpl/launcher.py",
            SRC_DIR / "riemann_rua/core/errors.py",
            SRC_DIR / "riemann_rua/core/geometry.py",
            SRC_DIR / "riemann_rua/core/models/script.py",
            SRC_DIR / "riemann_rua/robot/proxy.py",
            SRC_DIR / "riemann_rua/robot/control/driver.py",
            SRC_DIR / "riemann_rua/robot/control/ik.py",
            POLICY_DIR / "docs/evaluation_summary.md",
            RUNTIME_DIR / "prompts/ladders",
            RUNTIME_DIR / "skills",
            SRC_DIR / "riemann_rua/skills",
        ):
            self.assertFalse(removed.exists(), f"Eval-only branch must not contain {removed}")

    def test_clean_parse_obs_and_task_card_strip_privileged_fields(self) -> None:
        obs = _sample_obs(detailed="## Description\n\nPlace the object gently.", inject_privileged=True)
        snap = clean_parse_obs(obs, seq=1)
        for attr in ("step_limit", "steps_left", "task_name", "eval_seed", "layout", "depth", "success", "score"):
            self.assertFalse(hasattr(snap, attr))
        text, used = cards.task_card(snap)
        self.assertTrue(used["detailed_instruction"])
        self.assertIn("## Official Detail Description", text)
        for forbidden in ("deposit_coin", "Step budget", "steps_left", "Task:", "still receiving observations"):
            self.assertNotIn(forbidden, text)

    def test_robodojo_prompts_hash_and_free_of_audit_tokens(self) -> None:
        prompt = cards.system_prompt("robodojo")
        self.assertEqual(
            hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "53d8f65e174e172212a8194682c480a6dc23f56304c14a1b26963c0bf4da062b",
            "System prompt SHA-256 drifted from trained 27B prompt contract",
        )
        for n in range(1, 7):
            self.assertIn(f"# {n}. ", prompt)
        for forbidden in (
            "10.8·g - 1.9 cm",
            "still receiving observations",
            "step_limit",
            "steps_left",
            "The episode is over: ... SUCCESS",
            "25 mm",
            "over 10 mm",
            "over 3 mm",
            "last 2 cm",
            "2 cm wider",
            "pitch 60 and z 0.95",
            "within about 3 cm",
            "2 cm and 8 degrees",
            "store_laptop",
            "deposit_coin",
            "hang_mugs",
            "raise the score",
        ):
            self.assertNotIn(forbidden, prompt, f"Flagged token {forbidden!r} found in prompts/robodojo/")

    def test_static_rig_and_host_vlm_geom_methods(self) -> None:
        from riemann_rua.adapters.robodojo.clean.host import RobotHost
        from riemann_rua.adapters.robodojo.xpl.bridge import Bridge
        from riemann_rua.robot.control import rig

        # Static URDF rig constants (no R0 0.78 jam bound, no re-fitted heading or GAP0/GAP_PER_UNIT)
        self.assertAlmostEqual(rig.ARM_BASES["left"][1], math.pi / 2.0, places=12)
        self.assertAlmostEqual(rig.ARM_BASES["right"][1], math.pi / 2.0, places=12)
        self.assertEqual(rig.ROBODOJO.gripper.jammed, 0.90)
        self.assertEqual(rig.ROBODOJO.gripper.open_gap_m, 0.088)
        self.assertAlmostEqual(rig.finger_gap(0.5, True), 0.044, places=9)
        rig_src = (SRC_DIR / "riemann_rua" / "robot" / "control" / "rig.py").read_text(encoding="utf-8")
        for banned in ("fit_bases", "re-fitted", "in R0", "GAP0", "GAP_PER_UNIT", "0.78", "1.5710982518"):
            self.assertNotIn(banned, rig_src, f"Legacy token {banned!r} still in rig.py")

        # RobotHost._goto_points and _rotate_around_pivot import riemann_rua.robot.perception.vlm_geom cleanly
        snap = clean_parse_obs(_sample_obs(), seq=0)
        host = RobotHost(Bridge(), snap, scene=None)
        m1 = host._goto_points(
            "right",
            [(0.18, -0.18, 0.95), (0.22, -0.18, 0.95)],
            (0.20, -0.18, 1.05),
            dry_run=True,
        )
        self.assertTrue(m1.dry_run)
        m2 = host._rotate_around_pivot(
            "right",
            axis_world=(0.0, 0.0, 1.0),
            angle_deg=10.0,
            pivot_xyz=(0.20, -0.18, 0.95),
            dry_run=True,
        )
        self.assertTrue(m2.dry_run)

    def test_clean_stack_and_xpl_free_of_rollout_tuned_heuristics_and_privileged_access(self) -> None:
        self.assertEqual(list(clean_ik.SPEEDS.keys()), ["v1"])
        forbidden_tokens = (
            "SLIP_PITCH", "OPEN_RAISE_LAG_M", "SUSPECT_LAG_MM", "PRESSED_HOLD_M",
            "HELD_SHIFT_M", "THIN_HOLD_M", "FREE_GAP_M", "RELEASE_SHORT",
            "DROP_READING", "STOP_LAG_M", "RAISE_LAG_M", "CLEAR_RAISE_M",
            "NEAR_MISS_M", "FLIP_PITCH", "SWING_OFF_M", "OTHER_PUSH_M",
            "CONFIRMED_MIN", "HOVER_ABOVE", "LOOK_PITCHES", "HANG_NOTE_MIN",
            "CARRY_GAP", 'SPEEDS["v2"]', 'SPEEDS["v3"]',
        )
        docs_dir = (POLICY_DIR / "docs").resolve()
        for path in POLICY_DIR.rglob("*"):
            if not path.is_file() or path.suffix not in {".py", ".md", ".yml", ".yaml", ".sh"}:
                continue
            if docs_dir in path.resolve().parents:
                continue
            text = path.read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                self.assertNotIn(tok, text, f"Forbidden token {tok!r} in {path}")

        privileged_re = re.compile(
            r"TASK_ENV\.(success|reward_manager|step_lim|take_action_cnt|task_name|eval_seed|env_seeds)"
            r"|reward_manager\.get_score"
        )
        self.assertFalse((XPL_DIR / "policy").exists(), "Redundant duplicate xpl/policy/ must not exist")
        deploy_path = POLICY_DIR / "deploy.py"
        code_lines = [
            ln for ln in deploy_path.read_text(encoding="utf-8").splitlines()
            if not ln.lstrip().startswith(("#", "-", '"""', "'''"))
        ]
        self.assertIsNone(privileged_re.search("\n".join(code_lines)), f"Privileged TASK_ENV in {deploy_path}")

    def test_policy_riemann_rua_xpolicylab_layout_27b_config_and_model_template_compat(self) -> None:
        for name in (
            "__init__.py", "model.py", "deploy.py", "deploy.yml", "install.sh",
            "download_checkpoint.sh", "eval.sh", "setup_eval_policy_server.sh",
            "setup_eval_env_client.sh", "README.md",
            "runtime/pyproject.toml", "runtime/LICENSE", "runtime/NOTICE",
            "docs/submission_compliance.md", "docs/development_log.md",
            "docs/summary.md", "docs/riemann_rua_27b_serving.md",
            "docs/robodojo-xpolicylab.md",
        ):
            p = POLICY_DIR / name
            self.assertTrue(p.is_file(), f"Missing {p}")
            if name.endswith(".sh"):
                self.assertTrue(os.access(p, os.X_OK), f"Not executable: {p}")

        cfg = yaml.safe_load((POLICY_DIR / "deploy.yml").read_text(encoding="utf-8"))
        for required_key in (
            "policy_name", "protocol", "host", "port", "bench_name",
            "task_name", "env_cfg_type", "seed", "action_type", "eval_batch",
        ):
            self.assertIn(required_key, cfg, f"Missing required XPolicyLab key {required_key}")
        self.assertEqual(cfg["policy_name"], "Riemann-RUA")
        self.assertEqual(cfg["protocol"], "ws")
        self.assertEqual(cfg["eval_batch"], False)
        self.assertEqual(cfg["model"], "Riemann-RUA-27B")
        self.assertEqual(cfg["max_tokens"], 24576)
        self.assertEqual(cfg["tool_choice"], "required")
        self.assertTrue(cfg["deduplicate_images"])
        self.assertEqual(cfg["request_timeout_s"], 600.0)

        server_sh = (POLICY_DIR / "setup_eval_policy_server.sh").read_text(encoding="utf-8")
        self.assertIn("VLLM_MAX_PIXELS:-327680", server_sh)
        self.assertNotIn("262144", server_sh)
        self.assertIn("Riemann-RUA-27B", server_sh)
        self.assertIn("RIEMANN_RUA_RESOURCE_ROOT", server_sh)
        self.assertIn("VLLM_EXTRA_ARGS", server_sh)

        eval_sh = (POLICY_DIR / "eval.sh").read_text(encoding="utf-8")
        self.assertIn('ckpt_tag="${ckpt_name##*/}"', eval_sh)
        self.assertIn('additional_info="ckpt_name=${ckpt_tag},action_type=${action_type}"', eval_sh)

        readme_txt = (POLICY_DIR / "README.md").read_text(encoding="utf-8")
        self.assertIn("**Contributor:**", readme_txt)
        self.assertIn("RoboDojo LeaderBoard", readme_txt)
        self.assertNotIn("../../docs/", readme_txt, "Standalone XPolicyLab adapter README must not use ../../docs/ links")
        self.assertIn("[docs/submission_compliance.md](docs/submission_compliance.md)", readme_txt)
        self.assertIn("[docs/riemann_rua_27b_serving.md](docs/riemann_rua_27b_serving.md)", readme_txt)
        self.assertIn("[docs/summary.md](docs/summary.md)", readme_txt)
        # XPolicyLab CONTRIBUTING.md required section order and complete deploy.yml key documentation
        section_positions = [readme_txt.index(h) for h in ("## Installation", "## Data Processing", "## Training", "## Evaluation")]
        self.assertEqual(section_positions, sorted(section_positions), "Policy README section order drifted from XPolicyLab CONTRIBUTING.md")
        standard_keys = {
            "policy_name", "protocol", "host", "port", "bench_name",
            "task_name", "env_cfg_type", "seed", "action_type", "eval_batch", "gpu_id",
        }
        for extra_key in sorted(set(cfg.keys()) - standard_keys):
            self.assertIn(f"`{extra_key}", readme_txt, f"Extra deploy.yml key {extra_key!r} is undocumented in policy/Riemann-RUA/README.md")

        # Verify Model(cfg) works with zero-arg ModelTemplate.__init__(self) matching real XPolicyLab
        fake_mt = types.ModuleType("XPolicyLab.model_template")
        class _RealLikeModelTemplate:
            def __init__(self) -> None:
                self.model = None
        fake_mt.ModelTemplate = _RealLikeModelTemplate  # type: ignore[attr-defined]
        fake_xpl = types.ModuleType("XPolicyLab")
        fake_utils = types.ModuleType("XPolicyLab.utils")
        fake_pd = types.ModuleType("XPolicyLab.utils.process_data")
        fake_pd.get_robot_action_dim_info = (  # type: ignore[attr-defined]
            lambda name: {"arm_dim": [6, 6], "ee_dim": [1, 1]} if name == "arx_x5" else {"arm_dim": [7], "ee_dim": [1]}
        )
        with patch.dict(sys.modules, {
            "XPolicyLab": fake_xpl, "XPolicyLab.model_template": fake_mt,
            "XPolicyLab.utils": fake_utils, "XPolicyLab.utils.process_data": fake_pd,
        }), patch.dict(os.environ, {"EVAL_ENV_TYPE": "debug"}):
            mod = _load_module("riemann_rua_27b_policy_model_test", POLICY_DIR / "model.py")
            policy = mod.Model(cfg)
            policy.reset()
            policy.update_obs(_sample_obs())
            acts = policy.get_action()
            self.assertEqual(len(acts), 1)
            self.assertEqual(set(acts[0].keys()), {
                "left_arm_joint_state", "left_ee_joint_state",
                "right_arm_joint_state", "right_ee_joint_state",
            })
            self.assertTrue(policy.on_trial_end({}))

    def test_standalone_xpolicylab_adapter_copy_pr_ready(self) -> None:
        """Copying ONLY policy/Riemann-RUA/ into a fresh XPolicyLab/policy/Riemann-RUA tree must work standalone."""
        # 1) All Python files under policy/Riemann-RUA/ must pass XPolicyLab adapter static lint checks.
        for py in POLICY_DIR.rglob("*.py"):
            txt = py.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"parents\[[123]\]", txt), f"Fragile parents[1..3] in {py}")
            self.assertIsNone(
                re.search(r"cv2\.imdecode|np\.frombuffer|Image\.open|cv2\.imencode|COLOR_BGR2RGB|COLOR_RGB2BGR|\.\.\., ::-1", txt),
                f"Disallowed image decode/encode/channel-swap call in {py}",
            )

        # 2) Every markdown relative link inside policy/Riemann-RUA/ must resolve inside policy/Riemann-RUA/
        #    (except the official XPolicyLab pointer ../../README.md in policy/Riemann-RUA/README.md).
        link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        for md in POLICY_DIR.rglob("*.md"):
            text = md.read_text(encoding="utf-8")
            for target in link_re.findall(text):
                if target.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                if md == POLICY_DIR / "README.md" and target == "../../README.md":
                    continue
                resolved = (md.parent / target).resolve()
                self.assertTrue(
                    resolved.exists() and (resolved == POLICY_DIR.resolve() or POLICY_DIR.resolve() in resolved.parents),
                    f"Broken or escaping link {target!r} in {md.relative_to(REPO_ROOT)} -> {resolved}",
                )

        # 3) Copy ONLY policy/Riemann-RUA/ into an isolated mock XPolicyLab tree and execute Model lifecycle
        with tempfile.TemporaryDirectory(prefix="xpl-standalone-") as tmp:
            xpl_root = Path(tmp) / "XPolicyLab"
            dst_policy = xpl_root / "policy" / "Riemann-RUA"
            shutil.copytree(
                POLICY_DIR,
                dst_policy,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "results", "checkpoints"),
            )
            (xpl_root / "policy" / "__init__.py").write_text("", encoding="utf-8")
            (xpl_root / "README.md").write_text("# Mock XPolicyLab\n", encoding="utf-8")
            (xpl_root / "__init__.py").write_text("", encoding="utf-8")
            (xpl_root / "model_template.py").write_text(
                "class ModelTemplate:\n    def __init__(self):\n        self.model = None\n",
                encoding="utf-8",
            )
            (xpl_root / "utils").mkdir(parents=True)
            (xpl_root / "utils" / "__init__.py").write_text("", encoding="utf-8")
            (xpl_root / "utils" / "process_data.py").write_text(
                "def get_robot_action_dim_info(name):\n"
                "    return {'arm_dim': [6, 6], 'ee_dim': [1, 1]} if name == 'arx_x5' else {'arm_dim': [7], 'ee_dim': [1]}\n",
                encoding="utf-8",
            )

            probe = (
                "import hashlib, importlib, os, sys; from pathlib import Path; import numpy as np, yaml; "
                "dst = Path(sys.argv[1]); "
                "mod = importlib.import_module('XPolicyLab.policy.Riemann-RUA.model'); "
                "dep = __import__('XPolicyLab.policy.Riemann-RUA.deploy', fromlist=['eval_one_episode']); "
                "assert callable(dep.eval_one_episode); "
                "import riemann_rua, riemann_rua.resources as res, riemann_rua.harness.prompts as cards; "
                "assert Path(riemann_rua.__file__).resolve().is_relative_to((dst / 'runtime' / 'src').resolve()), riemann_rua.__file__; "
                "assert Path(res.RESOURCE_ROOT).resolve() == (dst / 'runtime').resolve(), res.RESOURCE_ROOT; "
                "prompt = cards.system_prompt('robodojo'); "
                "assert hashlib.sha256(prompt.encode('utf-8')).hexdigest() == '53d8f65e174e172212a8194682c480a6dc23f56304c14a1b26963c0bf4da062b'; "
                "cfg = yaml.safe_load((dst / 'deploy.yml').read_text(encoding='utf-8')); "
                "m = mod.Model(cfg); m.reset(); "
                "obs = {'instruction': 'test', 'state': {"
                "'left_arm_joint_state': [0.0]*6, 'left_ee_pose': [-0.3,-0.2,0.9,1,0,0,0], 'left_ee_joint_state': [1.0], "
                "'right_arm_joint_state': [0.0]*6, 'right_ee_pose': [0.3,-0.2,0.9,1,0,0,0], 'right_ee_joint_state': [1.0]}, "
                "'vision': {k: {'color': np.zeros((16,16,3), dtype=np.uint8)} for k in ('cam_head','cam_left_wrist','cam_right_wrist')}}; "
                "m.update_obs(obs); acts = m.get_action(); "
                "assert len(acts) == 1 and len(acts[0]) == 4; "
                "assert m.on_trial_end({}) is True"
            )
            env = {
                k: v for k, v in os.environ.items()
                if k not in {"PYTHONPATH", "RIEMANN_RUA_RESOURCE_ROOT"}
            }
            env["PYTHONPATH"] = str(Path(tmp))
            env["EVAL_ENV_TYPE"] = "debug"
            proc = subprocess.run(
                [sys.executable, "-c", probe, str(dst_policy)],
                cwd=str(dst_policy),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"Standalone XPolicyLab copy failed:\n{proc.stderr}\n{proc.stdout}")

    def test_sanitized_repo_no_private_leaks_or_hardcoded_credentials(self) -> None:
        private_patterns = (
            re.compile(r"(?<![A-Za-z0-9_])/(?:shared|home|root|Users|mnt|data_[^/\s]+)/"),
            re.compile(r"\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b"),
            re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
            re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"),
            re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
            re.compile(r"oracle_hook|fit_bases|seg_server|_canonical_observation|api\.example\.com"),
        )
        this_file = Path(__file__).resolve()
        for p in REPO_ROOT.rglob("*"):
            if ".git" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts or not p.is_file():
                continue
            if p.resolve() == this_file:
                continue
            if p.suffix not in {".py", ".md", ".yml", ".yaml", ".sh", ".json", ".toml"} and p.name != "NOTICE":
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            for pat in private_patterns:
                m = pat.search(text)
                if m is not None:
                    self.fail(
                        f"Disallowed private/sensitive pattern {pat.pattern!r} matched {m.group(0)!r} in {p.relative_to(REPO_ROOT)}"
                    )

        # Ensure stale status markers are absent from all runtime Python code
        for p in SRC_DIR.rglob("*.py"):
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("[PEAR Status", txt, f"Dead PEAR Status marker in {p}")
            self.assertNotIn("Q0-Preview", txt, f"Stale Q0-Preview mention in {p}")

    def test_robodojo_session_step_limit_and_direct_xpl_install(self) -> None:
        from riemann_rua.adapters.robodojo.xpl.bridge import Bridge
        from riemann_rua.adapters.robodojo.xpl.session import RoboDojoSession

        sess = RoboDojoSession(Bridge(), {})
        self.assertIsNone(sess.step_limit)

        model_src = (POLICY_DIR / "model.py").read_text(encoding="utf-8")
        self.assertIn("from XPolicyLab.model_template import ModelTemplate", model_src)
        self.assertNotIn("except ImportError", model_src)
        self.assertNotIn("parents[2]", model_src)

        install_src = (POLICY_DIR / "install.sh").read_text(encoding="utf-8")
        self.assertIn("XPolicyLab", install_src)
        self.assertIn("${RUNTIME_DIR}[xpolicylab]", install_src)
        self.assertIn("uv pip install", install_src)
        self.assertNotIn("git clone", install_src, "Self-contained install.sh must not clone external repos")

    def test_detailed_instruction_and_no_script_mode(self) -> None:
        from riemann_rua.adapters.robodojo.clean.host import RobotHost
        from riemann_rua.adapters.robodojo.xpl.adapter import PolicyHost
        from riemann_rua.adapters.robodojo.xpl.bridge import Bridge
        from riemann_rua.adapters.robodojo.xpl.session import RoboDojoSession
        from riemann_rua.harness import prompts as cards

        obs = _sample_obs()
        obs["instruction"] = "stack the blocks from bottom to top in the order of red, green, and blue"
        obs["extra_info"] = {"detailed_instruction": "Read the current language instruction to determine the required bottom-to-top color order."}
        snap = clean_parse_obs(obs, seq=0)
        card, used = cards.task_card(snap)
        self.assertTrue(used["detailed_instruction"])
        self.assertIn("red, green, and blue", card)
        self.assertIn("Read the current language instruction", card)

        # robot.task() exposes BOTH official obs["instruction"] and official detailed_instruction
        host = RobotHost(Bridge(), snap, scene=None)
        info = host._task()
        self.assertEqual(info.instruction, obs["instruction"])
        self.assertEqual(info.detailed_instruction, obs["extra_info"]["detailed_instruction"])
        self.assertIsNone(info.step_limit)
        st = host._state()
        self.assertIsNone(st.step_limit)
        self.assertIsNone(st.steps_left)
        self.assertIn("left", st.arms)

        # PolicyHost must reject script / RIEMANN_RUA_SCRIPT
        with self.assertRaises(ValueError):
            PolicyHost({"script": "/tmp/replay.py"})
        with patch.dict(os.environ, {"RIEMANN_RUA_SCRIPT": "/tmp/replay.py"}):
            with self.assertRaises(ValueError):
                PolicyHost({})

        # RoboDojoSession uses neutral tools/nudge/proxy
        sess = RoboDojoSession(Bridge(), {})
        self.assertEqual(sess.proxy, "riemann_rua.adapters.robodojo.clean.proxy")
        finish_tool = [t for t in sess.tools() if t["function"]["name"] == "finish"][0]
        self.assertEqual(finish_tool["function"]["parameters"]["properties"]["status"]["enum"], ["done", "keep_partial", "stuck"])
        self.assertNotIn("raise the score", sess.nudge_text())
        self.assertNotIn("not complete yet", sess.nudge_text().lower())

        # clean/scene.py has no -0.12..+0.55 triangulation z-filter
        scene_src = (CLEAN_DIR / "scene.py").read_text(encoding="utf-8")
        self.assertNotIn("table_z - 0.12", scene_src)
        self.assertNotIn("table_z + 0.55", scene_src)

        # episode.py has zero PEAR Status, zero still-receiving hint, zero premature finish refusal
        ep_src = (SRC_DIR / "riemann_rua" / "harness" / "episode.py").read_text(encoding="utf-8")
        self.assertNotIn("[PEAR Status", ep_src)
        self.assertNotIn("still receiving observations", ep_src)
        self.assertNotIn("Refused premature finish", ep_src)

    def test_strict_runtime_sys_modules_isolation(self) -> None:
        script = (
            "import sys; "
            "from riemann_rua.adapters.robodojo.xpl.adapter import PolicyHost; "
            "from riemann_rua.adapters.robodojo.xpl.session import RoboDojoSession; "
            "from riemann_rua.adapters.robodojo.clean.scene import Scene; "
            "from riemann_rua.adapters.robodojo.clean.host import RobotHost; "
            "from riemann_rua.robot.perception import vlm_geom; "
            "from riemann_rua.adapters.robodojo.clean import proxy; "
            "from riemann_rua.harness import prompts, episode; "
            "bad = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in ("
            "'riemann_rua.robot.control.driver', 'riemann_rua.robot.control.ik', "
            "'riemann_rua.robot.perception.rgbd', 'riemann_rua.robot.perception.rgb.scene', "
            "'riemann_rua.robot.perception.rgb.segmenter', "
            "'riemann_rua.robot.host', 'riemann_rua.robot.proxy', 'riemann_rua.robot.state', 'riemann_rua.robot.env_icl'))]; "
            "assert not bad, f'Forbidden legacy imports: {bad}'"
        )
        env = dict(os.environ)
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_language_instruction_and_persisted_detailed_instruction(self) -> None:
        from riemann_rua.adapters.robodojo.clean.host import RobotHost
        from riemann_rua.adapters.robodojo.xpl.bridge import Bridge
        from riemann_rua.harness import prompts as cards

        # Case A: language-conditioned task with both obs["instruction"] and official detailed_instruction
        obs0 = _sample_obs()
        obs0["instruction"] = "pour the red bottle into the white bowl"
        obs0["extra_info"] = {"detailed_instruction": "Read the current language instruction to identify the destination bowl."}
        snap0 = clean_parse_obs(obs0, seq=0)
        card, used = cards.task_card(snap0)
        self.assertTrue(used["detailed_instruction"])
        self.assertIn("pour the red bottle into the white bowl", card)
        self.assertIn("Read the current language instruction", card)

        # Case B: frame 1 omits extra_info["detailed_instruction"] -> frame 0 official detail persists alongside instruction
        obs1 = _sample_obs()
        obs1["instruction"] = obs0["instruction"]
        obs1.pop("extra_info", None)
        snap1 = clean_parse_obs(obs1, seq=1, previous=snap0)
        self.assertEqual(snap1.detailed_instruction, obs0["extra_info"]["detailed_instruction"])
        host = RobotHost(Bridge(), snap0, scene=None)
        host.snap = snap1
        info = host._task()
        self.assertEqual(info.instruction, obs0["instruction"])
        self.assertEqual(info.detailed_instruction, obs0["extra_info"]["detailed_instruction"])
        self.assertIn("pour the red bottle into the white bowl", str(info))
        self.assertIn("Read the current language instruction", str(info))

    def test_terminating_action_logged_and_24way_records_concurrency(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        import json
        from riemann_rua.adapters.robodojo.clean.driver import EpisodeOver
        from riemann_rua.adapters.robodojo.clean.host import RobotHost
        from riemann_rua.adapters.robodojo.xpl.session import RoboDojoSession
        from riemann_rua.harness.records import Records

        class _TwoStepBridge:
            def __init__(self) -> None:
                self.over = False
                self.verdict = None
                self.calls = 0
                self._obs1 = _sample_obs()
                self._obs1["extra_info"] = {"detailed_instruction": "Official detail."}

            def act(self, action):
                self.calls += 1
                if self.calls == 1:
                    return 1, self._obs1
                self.over = True
                self.verdict = {}
                raise EpisodeOver({})

        with tempfile.TemporaryDirectory() as tmp:
            rec = Records(Path(tmp), {})
            try:
                br = _TwoStepBridge()
                sess = RoboDojoSession(br, {})
                sess.rec = rec
                obs0 = _sample_obs()
                obs0["extra_info"] = {"detailed_instruction": "Official detail."}
                snap0 = clean_parse_obs(obs0, seq=0)
                sess._log_state(0, obs0, None)
                host = RobotHost(br, snap0, scene=None, on_step=sess._log_state)
                act = {
                    "left_arm_joint_state": [0.0] * 6,
                    "left_ee_joint_state": [1.0],
                    "right_arm_joint_state": [0.0] * 6,
                    "right_ee_joint_state": [1.0],
                }
                host.act(act)
                with self.assertRaises(EpisodeOver):
                    host.act(act)
            finally:
                rec.close()
            state_lines = [json.loads(ln) for ln in (rec.dir / "states.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            action_lines = [r for r in state_lines if "action" in r]
            self.assertEqual(len(action_lines), 2, f"Expected both actions logged, got {len(action_lines)}")
            self.assertEqual(action_lines[0].get("action_status"), "acknowledged")
            self.assertEqual(action_lines[-1].get("action_status"), "dispatched_unacknowledged")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            all_dirs: set[Path] = set()
            for _batch in range(3):
                def _make(_i: int) -> Path:
                    r = Records(root, {})
                    d = r.dir
                    r.close()
                    return d
                with ThreadPoolExecutor(max_workers=24) as pool:
                    dirs = list(pool.map(_make, range(24)))
                all_dirs.update(dirs)
            self.assertEqual(len(all_dirs), 72)

    def test_clean_proxy_install_pyproject_status_and_tile(self) -> None:
        import tomllib
        from riemann_rua.adapters.robodojo.clean import proxy as clean_proxy
        from riemann_rua.adapters.robodojo.clean.host import RobotHost
        from riemann_rua.adapters.robodojo.xpl.bridge import Bridge

        proxy_src = (CLEAN_DIR / "proxy.py").read_text(encoding="utf-8")
        self.assertNotIn("riemann_rua.robot.proxy", proxy_src)
        self.assertNotIn("riemann_rua.robot.perception.rgbd", proxy_src)
        self.assertNotIn("riemann_rua.robot.perception.rgb.scene", proxy_src)
        self.assertNotIn("riemann_rua.robot.control.driver", proxy_src)
        for banned in ("25 mm", "last 2 cm", "less than 2 cm", "5 mm too low", "step budget", "def depth(", "def measure_plane(", "def measure_pinch("):
            self.assertNotIn(banned, proxy_src)
        self.assertFalse(hasattr(clean_proxy.Robot, "depth"))
        self.assertFalse(hasattr(clean_proxy.Robot, "measure_plane"))
        self.assertFalse(hasattr(clean_proxy.Robot, "measure_pinch"))

        obs = _sample_obs()
        obs["extra_info"] = {"detailed_instruction": "Official detail description."}
        snap = clean_parse_obs(obs, seq=0)
        attached = []
        host = RobotHost(Bridge(), snap, scene=None, attach=lambda kind, img, cap: attached.append((kind, img, cap)))
        st_str = str(host._state())
        tk_str = str(host._task())
        self.assertNotIn("of None", st_str)
        self.assertNotIn("None left", st_str)
        self.assertNotIn("of None", tk_str)
        self.assertNotIn("None left", tk_str)

        host._look("all", tile=True)
        self.assertEqual(len(attached), 1)
        self.assertEqual(attached[0][1].shape[1], snap.images["head"].shape[1] * 3 + 12)

        for base_dir in (REPO_ROOT, RUNTIME_DIR):
            pp = tomllib.loads((base_dir / "pyproject.toml").read_text(encoding="utf-8"))
            for target, files in pp.get("tool", {}).get("setuptools", {}).get("data-files", {}).items():
                for rel in files:
                    self.assertTrue((base_dir / rel).exists(), f"Missing pyproject data-file under {base_dir}: {target} -> {rel}")
            for lf in pp.get("tool", {}).get("setuptools", {}).get("license-files", []):
                self.assertTrue((base_dir / lf).exists(), f"Missing license file under {base_dir}: {lf}")

        deploy_mod = _load_module("riemann_rua_deploy_hold_test", POLICY_DIR / "deploy.py")
        with self.assertRaises(RuntimeError):
            deploy_mod._hold_position({})
        cache = {}
        full_obs = {
            "state": {
                "left_arm_joint_state": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                "left_ee_joint_state": [0.25],
                "right_arm_joint_state": [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6],
                "right_ee_joint_state": [0.42],
            }
        }
        deploy_mod._record_valid_hold(cache, full_obs)
        partial_obs = {"state": {"left_arm_joint_state": [0.11, 0.21, 0.31, 0.41, 0.51, 0.61]}}
        hold = deploy_mod._hold_position(partial_obs, cache)
        self.assertEqual(hold["left_arm_joint_state"], [0.11, 0.21, 0.31, 0.41, 0.51, 0.61])
        self.assertEqual(hold["right_arm_joint_state"], [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6])
        self.assertEqual(hold["right_ee_joint_state"], [0.42])

    def test_clean_proxy_and_host_signature_parity(self) -> None:
        import inspect
        from riemann_rua.adapters.robodojo.clean import host as clean_host, proxy as clean_proxy

        for name in clean_host.PUBLIC:
            h_fn = getattr(clean_host.RobotHost, "_" + name)
            p_attr = getattr(clean_proxy.Robot, name)
            if isinstance(p_attr, property):
                self.assertEqual(len(inspect.signature(h_fn).parameters), 1, f"{name} property mismatch")
            else:
                self.assertEqual(
                    inspect.signature(p_attr),
                    inspect.signature(h_fn),
                    f"Signature mismatch on robot.{name}: proxy={inspect.signature(p_attr)} host={inspect.signature(h_fn)}",
                )

    def test_undispatched_step_and_post_motion_stale_hold_guard(self) -> None:
        from riemann_rua.adapters.robodojo.clean.driver import EpisodeOver
        from riemann_rua.adapters.robodojo.xpl.bridge import Bridge

        br = Bridge(poll_s=0.1)
        br.offer_obs(_sample_obs())
        br.conclude({})
        with self.assertRaises(EpisodeOver) as ctx:
            br.act({"left_arm_joint_state": [0.0] * 6})
        self.assertFalse(ctx.exception.dispatched)

        deploy_mod = _load_module("riemann_rua_deploy_stale_test", POLICY_DIR / "deploy.py")
        cache = {}
        good_obs = {
            "state": {
                "left_arm_joint_state": [0.1] * 6,
                "left_ee_joint_state": [0.5],
                "right_arm_joint_state": [0.6] * 6,
                "right_ee_joint_state": [0.35],
            }
        }
        deploy_mod._record_valid_hold(cache, good_obs)
        deploy_mod._record_valid_hold(cache, {"state": {"right_arm_joint_state": 0.9}})
        self.assertEqual(cache["right_arm_joint_state"], [0.6] * 6)

        class _PostMotionPartialEnv:
            def __init__(self):
                self.step = 0
                self.taken = []
            def is_episode_end(self):
                return self.step >= 3
            def get_obs(self):
                if self.step == 0:
                    return good_obs
                return {"state": {"left_arm_joint_state": [0.2] * 6, "left_ee_joint_state": [0.5]}}
            def take_action(self, action):
                self.taken.append(action)
                self.step += 1

        class _MoveThenFinishClient:
            def __init__(self):
                self.n = 0
            def call(self, func_name, obs=None):
                if func_name == "get_action":
                    self.n += 1
                    return [good_obs["state"]] if self.n == 1 else []
                return None

        env = _PostMotionPartialEnv()
        with self.assertRaises(RuntimeError):
            deploy_mod.eval_one_episode(env, _MoveThenFinishClient())
        self.assertEqual(len(env.taken), 1)


if __name__ == "__main__":
    unittest.main()
