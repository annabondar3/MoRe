import argparse
import os
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
BASE_TRAIN_SCRIPT = SCRIPT_DIR / "model_runs_copco_subj.py"
REDUCED_TRAIN_SCRIPT = SCRIPT_DIR / "_generated_model_runs_copco_subj_reduced.py"


SPLITS = {
    "l1_dysl_l2": {
        "group_split": "L1_dysl_L2",
        "train_population": "all",
        "test_population": "all",
    },
    "l1_dysl": {
        "group_split": "dyslexic",
        "train_population": "L1, dyslexic",
        "test_population": "all",
    },
    "l1_l2": {
        "group_split": "L1",
        "train_population": "non-dyslexic",
        "test_population": "all",
    },
}


MORE_SETTINGS = {
    "hard": "more_hard",
    "hard_shared": "more_hard_shared",
    "soft": "more_soft",
    "soft_shared": "more_soft_shared",
}


ROUTINGS = {
    "query": ["--query"],
    "decoder": ["--decoder"],
    "full": ["--query", "--decoder"],
}


def parse_csv_filter(value, allowed, label):
    if value == "all":
        return list(allowed)
    selected = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(selected) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown {label}: {unknown}. Allowed: {sorted(allowed)}")
    return selected


def ensure_reduced_train_script():
    source = BASE_TRAIN_SCRIPT.read_text(encoding="utf-8")
    old = "from model import MoRe"
    new = "from model_reduced_params import MoRe_reduced as MoRe"
    if old not in source:
        raise RuntimeError(f"Could not find import line to replace in {BASE_TRAIN_SCRIPT}")
    REDUCED_TRAIN_SCRIPT.write_text(source.replace(old, new, 1), encoding="utf-8")
    return REDUCED_TRAIN_SCRIPT


def checkpoint_path(save_dir, more, routing, split, atten_type, fold):
    cfg = SPLITS[split]
    return save_dir / (
        f"CELoss_COPCO_{routing}_routing_{more}_"
        f"{cfg['train_population']}_groups_subject_MoRe_"
        f"{atten_type}_newloss_fold{fold}.pth"
    )


def run_command(cmd, log_path, dry_run):
    print(" ".join(str(part) for part in cmd))
    print(f"log: {log_path}")
    if dry_run:
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        completed = subprocess.run(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}: {log_path}")


def start_command(cmd, log_path, dry_run):
    print(" ".join(str(part) for part in cmd))
    print(f"log: {log_path}")
    if dry_run:
        return None, None

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    return process, log_file


def main():
    parser = argparse.ArgumentParser(
        description="Run the CopCo new-subject MoRe training matrix."
    )
    parser.add_argument(
        "--model_variant",
        choices=["reduced", "full"],
        default="reduced",
        help="Use the reduced-parameter model or the original full model.",
    )
    parser.add_argument(
        "--base_results_dir",
        default=None,
        help="Root folder containing hard/, hard_shared/, soft/, soft_shared/. Defaults depend on --model_variant.",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated GPU pool, e.g. 0,1,2,3,4,6. If set, runs jobs concurrently.",
    )
    parser.add_argument(
        "--jobs_per_gpu",
        type=int,
        default=1,
        help="Number of concurrent training jobs to place on each GPU.",
    )
    parser.add_argument("--atten_type", default="local-g")
    parser.add_argument("--max_pred_len", type=int, default=120)
    parser.add_argument("--scanpath_gen_flag", type=int, default=1)
    parser.add_argument(
        "--splits",
        default="all",
        help="Comma-separated subset: l1_dysl_l2,l1_dysl,l1_l2 or all.",
    )
    parser.add_argument(
        "--more",
        default="all",
        help="Comma-separated subset: hard,hard_shared,soft,soft_shared or all.",
    )
    parser.add_argument(
        "--routings",
        default="all",
        help="Comma-separated subset: query,decoder,full or all.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip a run when all five fold checkpoints already exist.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print commands without running them.",
    )
    parser.add_argument(
        "--use_balanced_more",
        action="store_true",
        help="Train with MoRe_balanced and the auxiliary router overlap loss.",
    )
    parser.add_argument(
        "--expert_balance_lambda",
        type=float,
        default=0.0,
        help="Weight for the MoRe_balanced auxiliary router overlap loss.",
    )
    parser.add_argument("--expert_balance_beta_max", type=float, default=0.95)
    parser.add_argument("--expert_balance_beta_min", type=float, default=0.8)
    parser.add_argument("--expert_balance_beta_decay", type=float, default=0.999)
    args = parser.parse_args()

    splits = parse_csv_filter(args.splits, SPLITS.keys(), "split")
    more_names = parse_csv_filter(args.more, MORE_SETTINGS.keys(), "more setting")
    routing_names = parse_csv_filter(args.routings, ROUTINGS.keys(), "routing")
    if args.use_balanced_more and args.model_variant == "reduced":
        raise ValueError("MoRe_balanced is currently supported with --model_variant full.")

    if args.model_variant == "reduced":
        train_script = ensure_reduced_train_script()
        default_results_dir = "results/CopCo_reader_reduced"
    else:
        train_script = BASE_TRAIN_SCRIPT
        default_results_dir = "results/CopCo_reader"

    base_results_dir = Path(args.base_results_dir or default_results_dir)

    jobs = []

    for more_name in more_names:
        more_value = MORE_SETTINGS[more_name]
        for split in splits:
            split_cfg = SPLITS[split]
            save_dir = base_results_dir / more_name / split
            log_dir = save_dir / "logs"

            for routing in routing_names:
                if args.skip_existing:
                    expected = [
                        checkpoint_path(save_dir, more_value, routing, split, args.atten_type, fold)
                        for fold in range(5)
                    ]
                    if all(path.exists() for path in expected):
                        print(f"Skipping existing run: {more_name}/{split}/{routing}")
                        continue

                cmd = [
                    sys.executable,
                    str(train_script),
                    "--test_mode",
                    "subject",
                    "--atten_type",
                    args.atten_type,
                    "--save_data_folder",
                    str(save_dir),
                    "--scanpath_gen_flag",
                    str(args.scanpath_gen_flag),
                    "--max_pred_len",
                    str(args.max_pred_len),
                    "--more",
                    more_value,
                    "--group_split",
                    split_cfg["group_split"],
                    "--train_population",
                    split_cfg["train_population"],
                    "--test_population",
                    split_cfg["test_population"],
                    "--gpu",
                    "{gpu}",
                    *ROUTINGS[routing],
                ]
                if args.use_balanced_more:
                    cmd.extend(
                        [
                            "--use_balanced_more",
                            "--expert_balance_lambda",
                            str(args.expert_balance_lambda),
                            "--expert_balance_beta_max",
                            str(args.expert_balance_beta_max),
                            "--expert_balance_beta_min",
                            str(args.expert_balance_beta_min),
                            "--expert_balance_beta_decay",
                            str(args.expert_balance_beta_decay),
                        ]
                    )

                log_path = log_dir / f"{more_name}_{split}_{routing}.log"
                jobs.append((cmd, log_path))

    if args.gpus is None:
        for cmd, log_path in jobs:
            run_command([part.format(gpu=args.gpu) for part in cmd], log_path, args.dry_run)
        return

    gpu_pool = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpu_pool:
        raise ValueError("--gpus was provided but no GPU ids were parsed.")
    if args.jobs_per_gpu < 1:
        raise ValueError("--jobs_per_gpu must be >= 1.")

    gpu_slots = [
        gpu
        for gpu in gpu_pool
        for _ in range(args.jobs_per_gpu)
    ]

    if args.dry_run:
        for idx, (cmd, log_path) in enumerate(jobs):
            gpu = gpu_slots[idx % len(gpu_slots)]
            rendered_cmd = [part.format(gpu=gpu) for part in cmd]
            start_command(rendered_cmd, log_path, args.dry_run)
        return

    running = []
    available_slots = list(gpu_slots)
    next_job = 0

    while next_job < len(jobs) or running:
        while next_job < len(jobs) and available_slots:
            gpu = available_slots.pop(0)
            cmd, log_path = jobs[next_job]
            rendered_cmd = [part.format(gpu=gpu) for part in cmd]
            process, log_file = start_command(rendered_cmd, log_path, args.dry_run)
            running.append(
                {
                    "process": process,
                    "log_file": log_file,
                    "log_path": log_path,
                    "gpu": gpu,
                }
            )
            next_job += 1

        completed_index = None
        for idx, item in enumerate(running):
            code = item["process"].poll()
            if code is not None:
                item["log_file"].close()
                available_slots.append(item["gpu"])
                if code != 0:
                    raise RuntimeError(
                        f"Command on GPU {item['gpu']} failed with exit code {code}: {item['log_path']}"
                    )
                completed_index = idx
                break

        if completed_index is not None:
            running.pop(completed_index)
        else:
            import time

            time.sleep(30)


if __name__ == "__main__":
    main()
