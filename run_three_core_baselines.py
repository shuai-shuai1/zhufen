from __future__ import annotations

import argparse
import subprocess
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Run three core baselines for paper experiments.")
    parser.add_argument("--execute", action="store_true", default=False, help="Actually run training commands.")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--max_epoch", type=int, default=100)
    parser.add_argument("--seed", type=int, default=3407)
    return parser.parse_args()


def build_commands(args):
    base = [
        sys.executable,
        "tcn_pos_all_precluster.py",
        "--cuda",
        str(args.cuda),
        "--max_epoch",
        str(args.max_epoch),
        "--seed",
        str(args.seed),
        "--auto_profile_fallback",
    ]
    return {
        "baseline": base + ["--mode", "baseline", "--run_name", "paper_baseline"],
        "domain_adapt": base + ["--mode", "domain_adapt", "--run_name", "paper_domain_adapt"],
        "two_stage": base + ["--mode", "two_stage", "--run_name", "paper_two_stage"],
    }


def main():
    args = parse_args()
    commands = build_commands(args)
    for name, cmd in commands.items():
        print(f"[{name}] {' '.join(cmd)}")
    if not args.execute:
        print("\nAdd --execute to run all commands sequentially.")
        return
    for name, cmd in commands.items():
        print(f"\n[RUN] {name}")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

