import json
import itertools

from pathlib import Path

OUT = Path("manifests_g14")

OUT.mkdir(exist_ok=True)

BENCHMARKS = [
    "stiff_BDF2",
    "financial_BDF2",
    "financial_GL"
]

ETAS = [0.5,0.9]

SEEDS = [11,23,37,42,59]

CONFIGS = [
    # Analytic ideal
    (0,0.0,0.0,"depolarizing"),

    # Analytic gate-level noise
    (0,1e-4,1e-3,"depolarizing"),
    (0,1e-3,1e-2,"depolarizing"),
    (0,1e-3,1e-2,"amplitude_damping"),

    # Finite shots without gate noise
    (1024,0.0,0.0,"depolarizing"),
    (4096,0.0,0.0,"depolarizing"),
    (16384,0.0,0.0,"depolarizing"),

    # Finite shots with depolarizing noise
    (1024,1e-3,1e-2,"depolarizing"),
    (4096,1e-3,1e-2,"depolarizing"),
    (16384,1e-3,1e-2,"depolarizing"),

    # Finite shots with amplitude damping
    (4096,1e-3,1e-2,"amplitude_damping")
]

assert len(CONFIGS) == 11

rows = []

for benchmark,eta,seed,config in itertools.product(
    BENCHMARKS,
    ETAS,
    SEEDS,
    CONFIGS
):

    shots,p1,p2,model = config

    rows.append({
        "benchmark":benchmark,
        "eta":eta,
        "seed":seed,
        "shots":shots,
        "p1":p1,
        "p2":p2,
        "noise_model":model,
        "layers":3,
        "lr":0.03,
        "max_updates":100,
        "max_restarts":2,
        "pilot":0,
        "out":"results_g14"
    })

assert len(rows) == 330

keys = [
    (
        r["benchmark"],
        r["eta"],
        r["seed"],
        r["shots"],
        r["p1"],
        r["p2"],
        r["noise_model"]
    )
    for r in rows
]

assert len(set(keys)) == len(rows)

path = OUT/"G14.jsonl"

with path.open("w") as f:

    for row in rows:

        f.write(
            json.dumps(row)+"\n"
        )

target_solves = 0
source_solves = 0

for row in rows:

    selection = json.loads(
        (
            OUT/f"{row['benchmark']}_selection.json"
        ).read_text()
    )

    target_solves += (
        3*len(selection["targets"])
    )

    source_solves += len(
        selection["source_ids"]
    )

assert target_solves == 19800
assert source_solves == 10010

print("="*75)
print("G14 MAIN EXPERIMENT MANIFEST")
print("="*75)

print("Jobs:",len(rows))
print("Unique jobs:",len(set(keys)))
print("Benchmarks:",len(BENCHMARKS))
print("Seeds:",SEEDS)
print("Configurations:",len(CONFIGS))

print("Target solves:",target_solves)
print("Source solves:",source_solves)

print(
    "Total solves:",
    target_solves+source_solves
)

print("Manifest:",path)
print("G14 MANIFEST VALIDATION PASSED")

