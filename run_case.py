#!/usr/bin/env python3
"""Portable launcher for the archived experimental designs (zero-based case IDs)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# (manifest, driver, whether driver reads a manifest and index)
GROUPS = {
    "G1": ("manifests_v4_reduced/G1_main.jsonl", "cluster_task_v4.py", True),
    "G2": ("manifests_v4_reduced/G2_stepsize.jsonl", "cluster_task_v4.py", True),
    "G3": ("manifests_v4_reduced/G3_noise.jsonl", "cluster_task_v4.py", True),
    "G4": ("manifests_v4_reduced/G4_tolerance.jsonl", "cluster_task_v4.py", True),
    "G5": ("manifests_v4_reduced/G5_fractional.jsonl", "cluster_task_v4.py", True),
    "G1-G5-classical": ("manifests_v4_reduced/classical.jsonl", "cluster_task_v4.py", True),
    "G6": ("manifests_v5/G6_fixed_horizon.jsonl", "cluster_task_v5.py", True),
    "G6-classical": ("manifests_v5/G6_classical.jsonl", "cluster_task_v5.py", True),
    "G7": ("manifests_v5/G7_warm_comparison.jsonl", "cluster_task_v5.py", True),
    "G8": ("manifests_g89/G8.jsonl", "cluster_task_g89.py", True),
    "G9": ("manifests_g89/G9.jsonl", "cluster_task_g89.py", True),
    "G9-classical": ("manifests_g89/G9_classical.jsonl", "cluster_task_g89.py", True),
    "G10": ("manifests_g10/G10_sequential.jsonl", "cluster_task_g10.py", True),
    "G12": ("manifests_g12/G12.jsonl", "run_custom_g12.py", False),
    "G13": ("manifests_g13/G13.jsonl", "run_custom_g13.py", False),
    "G13-refinement": ("manifests_g13/G13_refinement.jsonl", "run_custom_g13.py", False),
    "G14": ("manifests_g14/G14.jsonl", "cluster_task_g14.py", True),
    "G14-e2e": ("manifests_g14/G14_e2e.jsonl", "cluster_task_g14_e2e.py", True),
    "G15": ("manifests_g15/G15_final.jsonl", "cluster_task_g15.py", True),
    "smoke-v4": ("manifests_v4_reduced/smoke.jsonl", "cluster_task_v4.py", True),
    "smoke-g89": ("manifests_g89/smoke.jsonl", "cluster_task_g89.py", True),
    "smoke-g10": ("manifests_g10/G10_smoke.jsonl", "cluster_task_g10.py", True),
    "smoke-g14": ("manifests_g14/G14_pilot.jsonl", "cluster_task_g14.py", True),
    "smoke-g14-e2e": ("manifests_g14/G14_e2e_pilot.jsonl", "cluster_task_g14_e2e.py", True),
}

def load_cases(group):
    manifest, _, _ = GROUPS[group]
    return [json.loads(line) for line in (ROOT / manifest).read_text().splitlines() if line.strip()]

def command(group, index):
    manifest, driver, takes_manifest = GROUPS[group]
    rows = load_cases(group)
    if not 0 <= index < len(rows):
        raise IndexError(f"{group}: case must be in 0..{len(rows)-1}")
    args = [sys.executable, "-u", driver]
    if takes_manifest:
        return args + [manifest, str(index)]
    for key, value in rows[index].items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                args.append(flag)
        else:
            args.extend([flag, str(value)])
    return args

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", nargs="?", choices=GROUPS)
    p.add_argument("--index", type=int)
    p.add_argument("--list", action="store_true", help="List case counts (or the selected manifest)")
    p.add_argument("--dry-run", action="store_true", help="Print command and selected configuration only")
    a = p.parse_args()
    if a.group is None:
        for k in GROUPS:
            print(f"{k:20s} {len(load_cases(k)):5d} cases")
        return
    rows = load_cases(a.group)
    if a.list:
        for i, row in enumerate(rows):
            print(i, json.dumps(row))
        return
    if a.index is None:
        p.error("--index is required unless --list is used")
    try:
        cmd = command(a.group, a.index)
    except IndexError as e:
        p.error(str(e))
    print("Configuration:", json.dumps(rows[a.index]), flush=True)
    print("Command:", cmd, flush=True)
    if not a.dry_run:
        raise SystemExit(subprocess.run(cmd, cwd=ROOT).returncode)

if __name__ == "__main__":
    main()
