import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml


def build_sweep_configs(base_cfg):
    # Fixed-comparison setup across all sweeps (alloc_n set per config = num_sentences / N)
    common = {
        "runs": 5,
        "n_list": {"start": 200, "stop": 1000, "step": 200},  # 200,400,600,800
        "methods": ["Uniform", "OD", "Sentence"],
    }

    sweeps = {
        "d": [5, 10, 20, 40],
        "L": [10, 20, 40],
        "N": [3000, 10000, 30000],
    }

    cfgs = []

    for d in sweeps["d"]:
        cfg = copy.deepcopy(base_cfg)
        cfg.update(common)
        cfg["d"] = d
        cfg["num_tokens"] = 20
        cfg["num_sentences"] = 10000
        cfg["alloc_n"] = cfg["num_sentences"]
        cfg["output_path"] = f"./results/sweeps/synthetic/d_{d}.pkl"
        cfgs.append(("d", d, cfg))

    for l in sweeps["L"]:
        cfg = copy.deepcopy(base_cfg)
        cfg.update(common)
        cfg["d"] = 10
        cfg["num_tokens"] = l
        cfg["num_sentences"] = 10000
        cfg["alloc_n"] = cfg["num_sentences"]
        cfg["output_path"] = f"./results/sweeps/synthetic/L_{l}.pkl"
        cfgs.append(("L", l, cfg))

    for n in sweeps["N"]:
        cfg = copy.deepcopy(base_cfg)
        cfg.update(common)
        cfg["d"] = 10
        cfg["num_tokens"] = 20
        cfg["num_sentences"] = n
        cfg["alloc_n"] = cfg["num_sentences"]
        cfg["output_path"] = f"./results/sweeps/synthetic/N_{n}.pkl"
        cfgs.append(("N", n, cfg))

    return cfgs


def write_configs(cfg_tuples, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for axis, value, cfg in cfg_tuples:
        path = out_dir / f"synthetic_dLN_{axis}_{value}.yaml"
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        written.append(path)
    return written


def run_configs(cfg_paths, project_root, python_exec, dry_run=False):
    for cfg in cfg_paths:
        cmd = [
            str(python_exec),
            "synthetic/synthetic.py",
            "--config",
            str(cfg),
        ]
        print("\n[run]", " ".join(cmd))
        if not dry_run:
            subprocess.run(cmd, cwd=project_root, check=True)


def main():
    parser = argparse.ArgumentParser(description="Generate and run synthetic d/L/N sweeps.")
    parser.add_argument(
        "--base-config",
        default="synthetic/config.yaml",
        help="Path to base synthetic config.",
    )
    parser.add_argument(
        "--out-config-dir",
        default="sweeps/synthetic",
        help="Directory to write generated sweep YAMLs.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable to run synthetic.py",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate configs and print commands without executing.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    base_config_path = project_root / args.base_config
    out_config_dir = project_root / args.out_config_dir

    with base_config_path.open("r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    cfg_tuples = build_sweep_configs(base_cfg)
    cfg_paths = write_configs(cfg_tuples, out_config_dir)

    print(f"Wrote {len(cfg_paths)} configs to {out_config_dir}")
    for p in cfg_paths:
        print(" -", p)

    run_configs(cfg_paths, project_root, Path(args.python), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
