import json
import csv
import math
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np

OUT = Path("results_g14_analysis")
OUT.mkdir(exist_ok=True)

issues = []

def read_json(p):
    try:
        return json.loads(p.read_text())
    except Exception as e:
        issues.append({
            "path": str(p),
            "error": str(e)
        })
        return None

def read_jsonl(p):
    if not p.exists():
        return
    with p.open() as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except Exception as e:
                issues.append({
                    "path": str(p),
                    "line": i,
                    "error": str(e)
                })

def save_csv(name, rows):
    rows = list(rows)
    if not rows:
        return
    keys = list(dict.fromkeys(
        k for r in rows for k in r
    ))
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def mean(x):
    x = [float(v) for v in x
         if v is not None and math.isfinite(float(v))]
    return float(np.mean(x)) if x else None

def median(x):
    x = [float(v) for v in x
         if v is not None and math.isfinite(float(v))]
    return float(np.median(x)) if x else None

def ratio(a, b):
    return a / b if b else None

def reduction(a, b):
    return 100 * (1 - b/a) if a else None

def noise_label(c):
    p1 = float(c.get("p1", 0))
    p2 = float(c.get("p2", 0))
    if p1 == 0 and p2 == 0:
        return "ideal"
    return (
        f"{c.get('noise_model')}"
        f"_p1={p1:g}_p2={p2:g}"
    )

def numeric(x):
    return isinstance(x, (int, float))

# ==================================================
# G14-A: controlled experiments
# ==================================================

a_runs = []
a_targets = []
a_sources = []
a_pairs = []
a_jobs = []

for d in sorted(Path("results_g14").glob("*")):
    if not d.is_dir():
        continue

    s = read_json(d / "summary.json")
    if s is None:
        continue

    c = s["configuration"]

    base = {
        "run_id": d.name,
        "benchmark": c["benchmark"],
        "eta": c["eta"],
        "seed": c["seed"],
        "shots": c["shots"],
        "p1": c["p1"],
        "p2": c["p2"],
        "noise_model": c["noise_model"],
        "noise": noise_label(c)
    }

    a_jobs.append({
        **base,
        "completed": s.get("completed"),
        "selected_targets": s.get("selected_targets"),
        **s.get("all_solves", {})
    })

    for method, m in s.get("methods", {}).items():
        a_runs.append({
            **base,
            "method": method,
            **m,
            "success_rate": ratio(
                m["successful"], m["runs"]
            ),
            "immediate_rate": ratio(
                m["immediate_acceptances"], m["runs"]
            )
        })

    a_sources.append({
        **base,
        **s.get("source", {})
    })

    targets = defaultdict(dict)

    for t in read_jsonl(d / "target_log.jsonl"):
        row = {**base, **t}
        a_targets.append(row)
        targets[t["target_id"]][t["method"]] = row

    for tid, methods in targets.items():
        if "matched" not in methods:
            continue

        m = methods["matched"]

        for baseline in ["random", "sequential"]:
            if baseline not in methods:
                continue

            b = methods[baseline]

            eligible = bool(
                m.get("source_available", 0)
                and not m.get("source_failed", 0)
            )

            if baseline == "sequential":
                eligible = eligible and bool(
                    b.get("source_available", 0)
                    and not b.get("source_failed", 0)
                )

            row = {
                **base,
                "target_id": tid,
                "baseline": baseline,
                "both_accepted": int(
                    bool(b.get("accepted"))
                    and bool(m.get("accepted"))
                ),
                "eligible": int(eligible)
            }

            for key in [
                "total_circuits",
                "total_shots",
                "optimizer_steps",
                "runtime_seconds",
                "initial_rho",
                "rho",
                "immediate_acceptance"
            ]:
                bv = b.get(key)
                mv = m.get(key)

                row["baseline_" + key] = bv
                row["matched_" + key] = mv

                if numeric(bv) and numeric(mv):
                    row["reduction_" + key] = reduction(
                        bv, mv
                    )

            a_pairs.append(row)

save_csv("g14a_jobs.csv", a_jobs)
save_csv("g14a_runs.csv", a_runs)
save_csv("g14a_sources.csv", a_sources)
save_csv("g14a_targets.csv", a_targets)
save_csv("g14a_pairs.csv", a_pairs)

groups = defaultdict(list)

for r in a_runs:
    key = (
        r["benchmark"], r["eta"], r["noise"],
        r["shots"], r["method"]
    )
    groups[key].append(r)

a_summary = []

for key, rr in sorted(groups.items()):
    benchmark, eta, noise, shots, method = key

    row = {
        "benchmark": benchmark,
        "eta": eta,
        "noise": noise,
        "shots": shots,
        "method": method,
        "jobs": len(rr),
        "seeds": len(set(r["seed"] for r in rr))
    }

    for k in [
        "runs", "successful", "failed",
        "immediate_acceptances", "source_failures",
        "optimizer_steps", "restarts",
        "invalid_costs", "out_of_range_costs",
        "objective_circuits", "gradient_circuits",
        "readout_circuits", "total_circuits",
        "total_shots", "fallbacks", "runtime_seconds"
    ]:
        row[k] = sum(r.get(k, 0) for r in rr)

    row["success_rate"] = ratio(
        row["successful"], row["runs"]
    )

    row["immediate_rate"] = ratio(
        row["immediate_acceptances"], row["runs"]
    )

    row["circuits_per_target"] = ratio(
        row["total_circuits"], row["runs"]
    )

    row["shots_per_target"] = ratio(
        row["total_shots"], row["runs"]
    )

    a_summary.append(row)

save_csv("g14a_method_summary.csv", a_summary)

# Paired results, grouped first by seed

seed_groups = defaultdict(list)

for r in a_pairs:
    if not r["both_accepted"] or not r["eligible"]:
        continue

    key = (
        r["benchmark"], r["eta"], r["noise"],
        r["shots"], r["baseline"], r["seed"]
    )
    seed_groups[key].append(r)

a_seed = []

for key, rr in sorted(seed_groups.items()):
    benchmark, eta, noise, shots, baseline, seed = key

    row = {
        "benchmark": benchmark,
        "eta": eta,
        "noise": noise,
        "shots": shots,
        "baseline": baseline,
        "seed": seed,
        "eligible_pairs": len(rr)
    }

    for k in [
        "total_circuits", "total_shots",
        "optimizer_steps", "runtime_seconds"
    ]:
        b = sum(r["baseline_" + k] for r in rr)
        m = sum(r["matched_" + k] for r in rr)

        row["baseline_" + k] = b
        row["matched_" + k] = m
        row["reduction_" + k] = reduction(b, m)

    a_seed.append(row)

save_csv("g14a_seed_comparisons.csv", a_seed)

# ==================================================
# G14-B: end-to-end experiments
# ==================================================

b_runs = []
b_pending = []
b_references = {}
b_trajectories = {}

for d in sorted(Path("results_g14_e2e").glob("*")):
    if not d.is_dir():
        continue

    p = d / "summary.json"

    if not p.exists():
        c = read_json(d / "config.json") or {}
        b_pending.append({
            "run_id": d.name,
            **c
        })
        continue

    s = read_json(p)

    if s is None:
        continue

    row = {
        "run_id": d.name,
        **s,
        "noise": noise_label(s)
    }

    row["completion_rate"] = ratio(
        s.get("steps_completed", 0),
        s.get("steps_requested", 0)
    )

    row["immediate_rate"] = ratio(
        s.get("immediate_acceptances", 0),
        s.get("newton_corrections", 0)
    )

    row["temporal_immediate_rate"] = ratio(
        s.get("temporal_immediate_acceptances", 0),
        s.get("temporal_initializations", 0)
    )

    b_runs.append(row)

    tp = d / "trajectory.npz"

    if tp.exists() and s.get("success") == 1:
        try:
            with np.load(tp, allow_pickle=False) as z:
                arrays = {
                    k: z[k] for k in z.files
                }

            b_trajectories[d.name] = arrays

            if s["method"] == "classical":
                key = (
                    s["regularity"],
                    s["alpha"],
                    s["h"],
                    s["T"]
                )
                b_references[key] = (
                    row, arrays
                )

        except Exception as e:
            issues.append({
                "path": str(tp),
                "error": str(e)
            })

# Compare trajectories only when the saved
# state arrays and time grids can be identified.

def get_state(arrays, n):
    candidates = [
        k for k, v in arrays.items()
        if v.ndim == 2
        and v.shape in [(n+1, 3), (3, n+1)]
    ]

    for k in ["Y", "y", "ys", "states",
              "trajectory", "solution"]:
        if k in candidates:
            v = arrays[k]
            return v if v.shape[0] == n+1 else v.T

    if len(candidates) == 1:
        v = arrays[candidates[0]]
        return v if v.shape[0] == n+1 else v.T

    return None

def get_time(arrays, n):
    for k in ["t", "time", "times", "ts", "t_grid"]:
        if k in arrays:
            v = arrays[k]
            if v.ndim == 1 and len(v) == n+1:
                return v
    return None

for r in b_runs:
    if r.get("method") == "classical":
        continue

    key = (
        r["regularity"], r["alpha"],
        r["h"], r["T"]
    )

    if not r.get("success"):
        continue

    if key not in b_references:
        continue

    if r["run_id"] not in b_trajectories:
        continue

    ref, ref_arrays = b_references[key]
    arrays = b_trajectories[r["run_id"]]
    n = r["steps_requested"]

    y = get_state(arrays, n)
    yr = get_state(ref_arrays, n)

    t = get_time(arrays, n)
    tr = get_time(ref_arrays, n)

    r["reference_discretization_error"] = ref.get(
        "max_error"
    )

    if y is None or yr is None:
        continue

    if t is None or tr is None:
        continue

    if not np.allclose(t, tr, rtol=0, atol=1e-12):
        continue

    e = np.linalg.norm(y - yr, axis=1)

    r["solver_error_max_l2"] = float(np.max(e))
    r["solver_error_final_l2"] = float(e[-1])

save_csv("g14b_runs.csv", b_runs)
save_csv("g14b_pending.csv", b_pending)

# Paired end-to-end comparisons

groups = defaultdict(dict)

for r in b_runs:
    if r["method"] not in ["random", "matched"]:
        continue

    key = (
        r["regularity"], r["alpha"], r["h"],
        r["T"], r["eta"], r["noise"],
        r["shots"], r["seed"]
    )

    groups[key][r["method"]] = r

b_pairs = []

for key, methods in sorted(groups.items()):
    if not {"random", "matched"} <= methods.keys():
        continue

    b = methods["random"]
    m = methods["matched"]

    row = dict(zip([
        "regularity", "alpha", "h", "T",
        "eta", "noise", "shots", "seed"
    ], key))

    row["random_success"] = b.get("success")
    row["matched_success"] = m.get("success")

    row["both_successful"] = int(
        bool(b.get("success"))
        and bool(m.get("success"))
        and b.get("completion_rate") == 1
        and m.get("completion_rate") == 1
    )

    for k in [
        "steps_completed",
        "newton_corrections",
        "optimizer_steps",
        "total_circuits",
        "total_shots",
        "runtime_seconds",
        "max_error",
        "max_nonlinear_residual",
        "solver_error_max_l2",
        "immediate_rate",
        "temporal_immediate_rate",
        "failed_corrections",
        "vqls_restarts",
        "step_retries",
        "fallbacks"
    ]:
        bv = b.get(k)
        mv = m.get(k)

        row["random_" + k] = bv
        row["matched_" + k] = mv

        if (
            row["both_successful"]
            and numeric(bv)
            and numeric(mv)
        ):
            row["reduction_" + k] = reduction(bv, mv)

    b_pairs.append(row)

save_csv("g14b_pairs.csv", b_pairs)

# Method-level summaries, including failures

groups = defaultdict(list)

for r in b_runs:
    key = (
        r["regularity"], r["alpha"], r["eta"],
        r["noise"], r["shots"], r["method"]
    )
    groups[key].append(r)

b_summary = []

for key, rr in sorted(groups.items()):
    row = dict(zip([
        "regularity", "alpha", "eta",
        "noise", "shots", "method"
    ], key))

    ok = [
        r for r in rr
        if r.get("success") == 1
        and r.get("completion_rate") == 1
    ]

    row["runs"] = len(rr)
    row["successful"] = len(ok)
    row["failed"] = len(rr) - len(ok)
    row["success_rate"] = ratio(len(ok), len(rr))

    for k in [
        "newton_corrections",
        "optimizer_steps",
        "total_circuits",
        "total_shots",
        "objective_circuits",
        "gradient_circuits",
        "readout_circuits",
        "runtime_seconds",
        "max_error",
        "max_nonlinear_residual",
        "solver_error_max_l2",
        "immediate_rate",
        "temporal_immediate_rate"
    ]:
        values = [r.get(k) for r in ok]
        row["mean_" + k] = mean(values)
        row["median_" + k] = median(values)

    for k in [
        "fallbacks", "failed_corrections",
        "step_retries", "vqls_restarts"
    ]:
        row["total_" + k] = sum(
            r.get(k, 0) for r in rr
        )

    b_summary.append(row)

save_csv("g14b_method_summary.csv", b_summary)

# ==================================================
# Validation report
# ==================================================

report = {
    "G14A": {
        "expected_jobs": 330,
        "summary_jobs": len(a_jobs),
        "completed_jobs": sum(
            r.get("completed") == 1 for r in a_jobs
        ),
        "target_solves": len(a_targets),
        "expected_target_solves": 19800,
        "successful_targets": sum(
            r.get("accepted") == 1 for r in a_targets
        ),
        "failed_targets": sum(
            r.get("accepted") != 1 for r in a_targets
        ),
        "source_solves": sum(
            r.get("runs", 0) for r in a_sources
        ),
        "failed_sources": sum(
            r.get("failed", 0) for r in a_sources
        ),
        "target_fallbacks": sum(
            r.get("fallbacks", 0) for r in a_targets
        ),
        "source_fallbacks": sum(
            r.get("fallbacks", 0) for r in a_sources
        ),
        "paired_comparisons": len(a_pairs),
        "eligible_successful_pairs": sum(
            r["eligible"] and r["both_accepted"]
            for r in a_pairs
        )
    },
    "G14B": {
        "expected_jobs": 654,
        "summary_jobs": len(b_runs),
        "without_summary": len(b_pending),
        "successful": sum(
            r.get("success") == 1
            and r.get("completion_rate") == 1
            for r in b_runs
        ),
        "unsuccessful": sum(
            r.get("success") != 1
            or r.get("completion_rate") != 1
            for r in b_runs
        ),
        "classical_references": len(b_references),
        "paired_comparisons": len(b_pairs),
        "both_successful_pairs": sum(
            r["both_successful"] for r in b_pairs
        ),
        "fallbacks": sum(
            r.get("fallbacks", 0) for r in b_runs
        ),
        "trajectory_comparisons": sum(
            "solver_error_max_l2" in r for r in b_runs
        )
    },
    "read_errors": len(issues)
}

save_csv("read_errors.csv", issues)

(OUT / "validation.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("\nAnalysis saved to:", OUT)

