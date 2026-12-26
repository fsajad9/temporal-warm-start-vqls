import argparse
import json
import time
import numpy as np

from pathlib import Path

from quantum_solver_g14 import (
    QuantumSolverG14
)


# =====================================================
# 1. Arguments
# =====================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--benchmark", required=True
)

parser.add_argument(
    "--eta", type=float, required=True
)

parser.add_argument(
    "--seed", type=int, default=11
)

parser.add_argument(
    "--shots", type=int, default=0
)

parser.add_argument(
    "--p1", type=float, default=0.0
)

parser.add_argument(
    "--p2", type=float, default=0.0
)

parser.add_argument(
    "--noise-model",
    default="depolarizing"
)

parser.add_argument(
    "--layers", type=int, default=3
)

parser.add_argument(
    "--lr", type=float, default=0.03
)

parser.add_argument(
    "--max-updates", type=int, default=100
)

parser.add_argument(
    "--max-restarts", type=int, default=2
)

parser.add_argument(
    "--pilot", type=int, default=0
)

parser.add_argument(
    "--out", default="results_g14"
)

args = parser.parse_args()

start = time.perf_counter()


# =====================================================
# 2. Load fixed Newton systems
# =====================================================

root = Path("manifests_g14")

with np.load(
    root/f"{args.benchmark}_systems.npz",
    allow_pickle=False
) as data:

    J = data["J"].copy()
    b = data["b"].copy()

    step = data["step"].copy()
    iteration = data["newton_iter"].copy()

    exact_direction = (
        data["exact_direction"].copy()
    )

selection = json.loads(
    (
        root/f"{args.benchmark}_selection.json"
    ).read_text()
)

targets = selection["targets"]

if args.pilot:

    targets = [
        row for row in targets
        if row["step"] in [2,90,200]
    ]

assert len(targets) > 0

source_ids = sorted({
    row[key]
    for row in targets
    for key in [
        "matched_source",
        "sequential_source"
    ]
})

shots = (
    None if args.shots == 0
    else args.shots
)

name = (
    f"{args.benchmark}"
    f"_eta{args.eta:g}"
    f"_{args.noise_model}"
    f"_p1{args.p1:g}"
    f"_p2{args.p2:g}"
    f"_shots{args.shots}"
    f"_seed{args.seed}"
)

out = Path(args.out)/name

out.mkdir(
    parents=True,
    exist_ok=True
)

(out/"config.json").write_text(
    json.dumps(vars(args),indent=2)
)

(out/"selection.json").write_text(
    json.dumps({
        "targets":targets,
        "source_ids":source_ids
    },indent=2)
)

# Prevent accidental reuse of old logs.

for filename in [
    "source_log.jsonl",
    "target_log.jsonl",
    "iteration_log.jsonl",
    "summary.json"
]:

    path = out/filename

    if path.exists():

        raise RuntimeError(
            f"Existing output: {path}"
        )


# =====================================================
# 3. Initialize solver
# =====================================================

solver = QuantumSolverG14(
    layers=args.layers,
    shots=shots,
    p1=args.p1,
    p2=args.p2,
    noise_model=args.noise_model,
    seed=args.seed,
    lr=args.lr,
    max_updates=args.max_updates,
    max_restarts=args.max_restarts
)

print("="*75)
print("G14 CONTROLLED EXPERIMENT")
print("="*75)

print("Configuration:",name)
print("Targets:",len(targets))
print("Sources:",len(source_ids))
print("Output:",out)


# =====================================================
# 4. Logging and validation
# =====================================================

def clean_json(obj):

    if isinstance(obj,dict):

        return {
            k:clean_json(v)
            for k,v in obj.items()
        }

    if isinstance(obj,(list,tuple)):

        return [
            clean_json(v)
            for v in obj
        ]

    if isinstance(obj,np.generic):

        return clean_json(obj.item())

    if isinstance(obj,float):

        return (
            obj if np.isfinite(obj)
            else None
        )

    return obj


def append_json(filename,row):

    with (out/filename).open("a") as f:

        f.write(
            json.dumps(
                clean_json(row),
                allow_nan=False
            )+"\n"
        )

        f.flush()


def validate_result(i,delta,m):

    assert m["fallbacks"] == 0

    assert m["total_circuits"] == (
        m["objective_circuits"]
        +m["gradient_circuits"]
        +m["readout_circuits"]
    )

    if shots is not None:

        assert m["total_shots"] == (
            shots*m["total_circuits"]
        )

    else:

        assert m["total_shots"] == 0

    if m["accepted"]:

        assert delta is not None

        rho = (
            np.linalg.norm(
                J[i]@delta-b[i]
            )
            /np.linalg.norm(b[i])
        )

        assert rho <= args.eta+1e-12

        assert abs(
            rho-m["rho"]
        ) < 1e-12

    else:

        assert delta is None

    if m["immediate_acceptance"]:

        assert m["optimizer_steps"] == 0
        assert m["gradient_circuits"] == 0
        assert m["objective_circuits"] == 0


def direction_overlap(i,delta):

    if delta is None:

        return None

    norm = np.linalg.norm(delta)

    if norm <= 1e-30:

        return None

    u = delta/norm

    return float(
        abs(u@exact_direction[i])**2
    )


# =====================================================
# 5. Independently generate source parameters
# =====================================================

history_theta = {}

source_records = []

for count,i in enumerate(source_ids,1):

    delta,theta,m,hist = solver.solve(
        J[i],
        b[i],
        args.eta,
        theta_init=None,
        system_id=i
    )

    validate_result(i,delta,m)

    if m["accepted"]:

        history_theta[i] = theta.copy()

    row = {
        "source_id":i,
        "step":int(step[i]),
        "newton_iter":int(iteration[i]),
        "condition_number":
            float(np.linalg.cond(J[i])),
        "direction_overlap":
            direction_overlap(i,delta),
        **m
    }

    source_records.append(row)

    append_json(
        "source_log.jsonl",row
    )

    for record in hist:

        append_json(
            "iteration_log.jsonl",
            {
                "phase":"source",
                "system_id":i,
                "method":"random",
                **record
            }
        )

    print(
        f"SOURCE {count}/{len(source_ids)}",
        f"id={i}",
        f"accepted={m['accepted']}",
        f"updates={m['optimizer_steps']}",
        f"circuits={m['total_circuits']}",
        f"shots={m['total_shots']}",
        f"runtime={m['runtime_seconds']:.3f}",
        flush=True
    )

    # Save successful parameters incrementally.

    np.savez_compressed(
        out/"source_parameters.npz",
        ids=np.array(
            list(history_theta),
            dtype=int
        ),
        theta=np.array(
            list(history_theta.values())
        )
    )


# =====================================================
# 6. Controlled target comparisons
# =====================================================

target_records = []

for count,target in enumerate(targets,1):

    i = target["target_id"]

    methods = [
        ("random",None),
        (
            "sequential",
            target["sequential_source"]
        ),
        (
            "matched",
            target["matched_source"]
        )
    ]

    for method,source_id in methods:

        source_available = (
            source_id is not None
            and source_id in history_theta
        )

        init = (
            history_theta[source_id].copy()
            if source_available
            else None
        )

        delta,theta,m,hist = solver.solve(
            J[i],
            b[i],
            args.eta,
            theta_init=init,
            system_id=i
        )

        validate_result(i,delta,m)

        row = {
            **target,
            "method":method,
            "source_id":source_id,
            "source_available":
                int(source_available),
            "source_failed":
                int(
                    source_id is not None
                    and not source_available
                ),
            "random_initialization":
                int(init is None),
            "direction_overlap":
                direction_overlap(i,delta),
            **m
        }

        target_records.append(row)

        append_json(
            "target_log.jsonl",row
        )

        for record in hist:

            append_json(
                "iteration_log.jsonl",
                {
                    "phase":"target",
                    "system_id":i,
                    "method":method,
                    **record
                }
            )

        print(
            f"TARGET {count}/{len(targets)}",
            f"id={i}",
            f"method={method}",
            f"source_available={int(source_available)}",
            f"accepted={m['accepted']}",
            f"updates={m['optimizer_steps']}",
            f"circuits={m['total_circuits']}",
            f"shots={m['total_shots']}",
            f"runtime={m['runtime_seconds']:.3f}",
            flush=True
        )


# =====================================================
# 7. Final summary
# =====================================================

def summarize(records):

    return {
        "runs":len(records),

        "successful":
            sum(r["accepted"] for r in records),

        "failed":
            sum(
                1-r["accepted"]
                for r in records
            ),

        "immediate_acceptances":
            sum(
                r["immediate_acceptance"]
                for r in records
            ),

        "source_failures":
            sum(
                r.get("source_failed",0)
                for r in records
            ),

        "optimizer_steps":
            sum(
                r["optimizer_steps"]
                for r in records
            ),

        "restarts":
            sum(
                r["restarts"]
                for r in records
            ),

        "invalid_costs":
            sum(
                r["invalid_costs"]
                for r in records
            ),

        "out_of_range_costs":
            sum(
                r["out_of_range_costs"]
                for r in records
            ),

        "objective_circuits":
            sum(
                r["objective_circuits"]
                for r in records
            ),

        "gradient_circuits":
            sum(
                r["gradient_circuits"]
                for r in records
            ),

        "readout_circuits":
            sum(
                r["readout_circuits"]
                for r in records
            ),

        "total_circuits":
            sum(
                r["total_circuits"]
                for r in records
            ),

        "total_shots":
            sum(
                r["total_shots"]
                for r in records
            ),

        "fallbacks":
            sum(
                r["fallbacks"]
                for r in records
            ),

        "runtime_seconds":
            sum(
                r["runtime_seconds"]
                for r in records
            )
    }


assert len(source_records) == len(source_ids)

assert len(target_records) == (
    3*len(targets)
)

summary = {
    "configuration":vars(args),
    "completed":1,
    "selected_targets":len(targets),
    "source":summarize(source_records),
    "methods":{},
    "runtime_seconds":
        time.perf_counter()-start
}

for method in [
    "random","sequential","matched"
]:

    records = [
        r for r in target_records
        if r["method"] == method
    ]

    summary["methods"][method] = (
        summarize(records)
    )

summary["all_solves"] = summarize(
    source_records+target_records
)

(out/"summary.json").write_text(
    json.dumps(
        clean_json(summary),
        indent=2,
        allow_nan=False
    )
)

print("\nFINAL SUMMARY")

print(
    json.dumps(
        clean_json(summary),
        indent=2
    )
)

print("\nG14 CONTROLLED JOB COMPLETED")

