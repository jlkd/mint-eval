#!/usr/bin/env python
"""Resumable, memory-safe MINT evaluation on the four LIBERO suites.

LeRobot's stock evaluator constructs every requested LIBERO task before it
loads the policy.  Forty EGL contexts plus MINT-4B exceed a 16 GB GPU.  This
runner loads the policy once and creates exactly one task/initial-state
environment at a time while otherwise using LeRobot's official rollout and
processor implementations.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

# LIBERO reads its configuration during import and otherwise prompts on stdin.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("LIBERO_CONFIG_PATH", str(PROJECT_ROOT / ".libero"))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import gymnasium as gym
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.envs.libero import LiberoEnv, _get_suite, get_task_init_states
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.scripts import lerobot_eval as lerobot_eval_module
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import init_logging


DEFAULT_SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
PAPER_SUCCESS_RATES = {
    "libero_spatial": 97.4,
    "libero_object": 99.6,
    "libero_goal": 98.2,
    "libero_10": 97.8,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=Path("checkpoints/policy"))
    parser.add_argument("--tokenizer", type=Path, default=Path("checkpoints/tokenizer"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suites", default=DEFAULT_SUITES)
    parser.add_argument(
        "--task-ids",
        default=None,
        help="Comma-separated task IDs applied to every suite; default is all tasks.",
    )
    parser.add_argument("--episodes-per-task", type=int, default=1)
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--n-action-steps", type=int, default=4)
    parser.add_argument("--observation-size", type=int, default=256)
    parser.add_argument(
        "--record-first-task-per-suite",
        action="store_true",
        help="Save a video only for init state 0 of task 0 in each suite.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Refuse to use an existing episodes.jsonl instead of resuming it.",
    )
    parser.add_argument(
        "--show-progress",
        action="store_true",
        help="Show LeRobot's per-control-step tqdm bars (very noisy for 2,000 episodes).",
    )
    return parser.parse_args()


def parse_csv_ints(value: str | None) -> list[int] | None:
    if value is None:
        return None
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("--task-ids must contain at least one integer")
    return sorted(set(values))


def durable_append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON at {path}:{line_number}") from exc
    return records


def record_key(record: dict[str, Any]) -> tuple[str, int, int]:
    return (record["suite"], int(record["task_id"]), int(record["init_state_index"]))


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total == 0:
        return None
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * ((proportion * (1 - proportion) / total + z * z / (4 * total * total)) ** 0.5)
        / denominator
    )
    return [100 * (centre - margin), 100 * (centre + margin)]


def make_summary(
    records: list[dict[str, Any]],
    suites: list[str],
    task_ids: list[int] | None,
    episodes_per_task: int,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["suite"]].append(record)

    per_suite: dict[str, Any] = {}
    for suite in suites:
        suite_records = grouped[suite]
        successes = sum(bool(record["success"]) for record in suite_records)
        count = len(suite_records)
        per_suite[suite] = {
            "episodes_complete": count,
            "successes": successes,
            "success_rate_percent": 100 * successes / count if count else None,
            "wilson_95_percent": wilson_interval(successes, count),
            "paper_success_rate_percent": PAPER_SUCCESS_RATES.get(suite),
            "mean_episode_seconds": (
                float(np.mean([record["eval_seconds"] for record in suite_records]))
                if suite_records
                else None
            ),
        }

    selected_records = [record for record in records if record["suite"] in suites]
    total_successes = sum(bool(record["success"]) for record in selected_records)
    total_count = len(selected_records)
    tasks_per_suite = len(task_ids) if task_ids is not None else 10
    expected = len(suites) * tasks_per_suite * episodes_per_task
    return {
        "protocol": {
            "suites": suites,
            "task_ids": task_ids if task_ids is not None else list(range(10)),
            "episodes_per_task": episodes_per_task,
            "expected_episodes": expected,
        },
        "progress": {
            "episodes_complete": total_count,
            "episodes_expected": expected,
            "fraction_complete": total_count / expected if expected else 1.0,
        },
        "per_suite": per_suite,
        "overall": {
            "episodes_complete": total_count,
            "successes": total_successes,
            "success_rate_percent": 100 * total_successes / total_count if total_count else None,
            "wilson_95_percent": wilson_interval(total_successes, total_count),
            "paper_success_rate_percent": 98.3,
        },
    }


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    args = parse_args()
    if args.episodes_per_task < 1 or args.episodes_per_task > 50:
        raise ValueError("--episodes-per-task must be in [1, 50] for LIBERO's fixed init states")

    args.policy = args.policy.expanduser().resolve()
    args.tokenizer = args.tokenizer.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    suites = [suite.strip() for suite in args.suites.split(",") if suite.strip()]
    task_ids_filter = parse_csv_ints(args.task_ids)
    if not suites:
        raise ValueError("--suites must contain at least one suite")
    if not args.policy.is_dir() or not args.tokenizer.is_dir():
        raise FileNotFoundError("Both --policy and --tokenizer must be local checkpoint directories")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = args.output_dir / "episodes.jsonl"
    summary_path = args.output_dir / "summary.json"
    metadata_path = args.output_dir / "run_metadata.json"
    if args.no_resume and episodes_path.exists():
        raise FileExistsError(f"Refusing existing result file: {episodes_path}")

    records = load_records(episodes_path)
    completed = {record_key(record) for record in records}

    init_logging()
    register_third_party_plugins()
    if not args.show_progress:
        lerobot_eval_module.inside_slurm = lambda: True
    set_seed(args.start_seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    metadata = {
        "created_unix_time": time.time(),
        "git_revision": git_revision(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "policy": str(args.policy),
        "tokenizer": str(args.tokenizer),
        "suites": suites,
        "task_ids": task_ids_filter,
        "episodes_per_task": args.episodes_per_task,
        "start_seed": args.start_seed,
        "n_action_steps": args.n_action_steps,
        "observation_size": args.observation_size,
        "resumed_records": len(records),
    }
    atomic_json(metadata_path, metadata)

    print(f"Loading policy once from {args.policy}", flush=True)
    policy_cfg = PreTrainedConfig.from_pretrained(
        args.policy,
        cli_overrides=[
            f"--vqvae_name_or_path={args.tokenizer}",
            f"--n_action_steps={args.n_action_steps}",
            "--device=cuda",
        ],
    )
    policy_cfg.pretrained_path = args.policy
    env_cfg = LiberoEnvConfig(
        task=",".join(suites),
        observation_height=args.observation_size,
        observation_width=args.observation_size,
    )
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map={})
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=str(args.policy),
        preprocessor_overrides={
            "device_processor": {"device": "cuda"},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy_cfg
    )
    print(
        f"Policy ready; CUDA allocated={torch.cuda.memory_allocated() / 2**30:.2f} GiB, "
        f"resuming {len(records)} completed episodes",
        flush=True,
    )

    for suite_name in suites:
        task_suite = _get_suite(suite_name)
        available_task_ids = list(range(task_suite.n_tasks))
        selected_task_ids = task_ids_filter if task_ids_filter is not None else available_task_ids
        invalid_ids = sorted(set(selected_task_ids) - set(available_task_ids))
        if invalid_ids:
            raise ValueError(f"Invalid task IDs for {suite_name}: {invalid_ids}")

        for task_id in selected_task_ids:
            task = task_suite.get_task(task_id)
            number_of_init_states = len(get_task_init_states(task_suite, task_id))
            if args.episodes_per_task > number_of_init_states:
                raise ValueError(
                    f"{suite_name} task {task_id} has only {number_of_init_states} init states"
                )

            pending_init_states = [
                init_state_index
                for init_state_index in range(args.episodes_per_task)
                if (suite_name, task_id, init_state_index) not in completed
            ]
            for init_state_index in range(args.episodes_per_task):
                if (suite_name, task_id, init_state_index) in completed:
                    print(f"SKIP {suite_name} task={task_id} init={init_state_index}", flush=True)
            if not pending_init_states:
                continue

            first_pending_init_state = pending_init_states[0]

            def make_one_env() -> LiberoEnv:
                return LiberoEnv(
                    task_suite=task_suite,
                    task_id=task_id,
                    task_suite_name=suite_name,
                    obs_type=env_cfg.obs_type,
                    render_mode=env_cfg.render_mode,
                    observation_width=args.observation_size,
                    observation_height=args.observation_size,
                    init_states=True,
                    episode_index=first_pending_init_state,
                    control_mode=env_cfg.control_mode,
                )

            vector_env: gym.vector.SyncVectorEnv | None = None
            try:
                vector_env = gym.vector.SyncVectorEnv(
                    [make_one_env], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
                )
                for init_state_index in pending_init_states:
                    # Reuse the MuJoCo/EGL context for all 50 fixed states of
                    # this task. LiberoEnv.reset reads this index each time.
                    vector_env.envs[0]._init_state_id = init_state_index
                    seed = args.start_seed + init_state_index
                    should_record = (
                        args.record_first_task_per_suite and task_id == 0 and init_state_index == 0
                    )
                    video_dir = args.output_dir / "videos" / suite_name / f"task_{task_id:02d}"

                    print(
                        f"RUN {suite_name} task={task_id} init={init_state_index} "
                        f"seed={seed} instruction={task.language!r}",
                        flush=True,
                    )
                    started = time.time()
                    with torch.inference_mode():
                        result = lerobot_eval_module.eval_policy(
                            env=vector_env,
                            policy=policy,
                            env_preprocessor=env_preprocessor,
                            env_postprocessor=env_postprocessor,
                            preprocessor=preprocessor,
                            postprocessor=postprocessor,
                            n_episodes=1,
                            max_episodes_rendered=1 if should_record else 0,
                            videos_dir=video_dir if should_record else None,
                            start_seed=seed,
                        )

                    episode = result["per_episode"][0]
                    record = {
                        "suite": suite_name,
                        "task_id": task_id,
                        "task_name": task.name,
                        "instruction": task.language,
                        "init_state_index": init_state_index,
                        "seed": seed,
                        "success": bool(episode["success"]),
                        "sum_reward": float(episode["sum_reward"]),
                        "max_reward": float(episode["max_reward"]),
                        "eval_seconds": time.time() - started,
                        "video_paths": result.get("video_paths", []),
                    }
                    durable_append(episodes_path, record)
                    records.append(record)
                    completed.add(record_key(record))
                    summary = make_summary(records, suites, task_ids_filter, args.episodes_per_task)
                    atomic_json(summary_path, summary)
                    print(
                        f"DONE success={record['success']} reward={record['sum_reward']:.3f} "
                        f"seconds={record['eval_seconds']:.1f} "
                        f"progress={summary['progress']['episodes_complete']}/"
                        f"{summary['progress']['episodes_expected']}",
                        flush=True,
                    )
            finally:
                if vector_env is not None:
                    vector_env.close()
                gc.collect()
                torch.cuda.empty_cache()

    summary = make_summary(records, suites, task_ids_filter, args.episodes_per_task)
    atomic_json(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
