import json
import itertools

from pathlib import Path

OUT = Path("manifests_g14")

OUT.mkdir(exist_ok=True)

REGULARITIES = [
    "smooth","singular"
]

ALPHAS = [0.7,0.8,0.9]

ETAS = [0.5,0.9]

SEEDS = [11,23,37]

METHODS = [
    "random","matched"
]

CONFIGS = [
    (0,0.0,0.0,"depolarizing"),
    (0,1e-4,1e-3,"depolarizing"),
    (0,1e-3,1e-2,"depolarizing"),

    (1024,0.0,0.0,"depolarizing"),
    (4096,0.0,0.0,"depolarizing"),

    (1024,1e-3,1e-2,"depolarizing"),
    (4096,1e-3,1e-2,"depolarizing"),
    (16384,1e-3,1e-2,"depolarizing"),

    (4096,1e-3,1e-2,"amplitude_damping")
]

rows = []

for reg,alpha,eta,seed,method,config in (
    itertools.product(
        REGULARITIES,
        ALPHAS,
        ETAS,
        SEEDS,
        METHODS,
        CONFIGS
    )
):

    shots,p1,p2,model = config

    rows.append({
        "regularity":reg,
        "alpha":alpha,
        "h":0.02,
        "T":2.0,
        "method":method,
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
        "max_step_retries":3,
        "newton_tol":1e-10,
        "newton_maxiter":100,
        "out":"results_g14_e2e"
    })

assert len(rows) == 648

classical = []

for reg,alpha in itertools.product(
    REGULARITIES,ALPHAS
):

    classical.append({
        "regularity":reg,
        "alpha":alpha,
        "h":0.02,
        "T":2.0,
        "method":"classical",
        "eta":0.5,
        "seed":11,
        "shots":0,
        "p1":0.0,
        "p2":0.0,
        "noise_model":"depolarizing",
        "newton_tol":1e-13,
        "newton_maxiter":100,
        "out":"results_g14_e2e"
    })

assert len(classical) == 6

all_rows = classical+rows

def write_manifest(name,records):

    path = OUT/name

    with path.open("w") as f:

        for row in records:

            f.write(
                json.dumps(row)+"\n"
            )

    print(path,len(records))


write_manifest(
    "G14_e2e.jsonl",
    all_rows
)

# Pilot: full 100-step trajectories
# at alpha=0.8, seed=11.

pilot = [
    dict(
        row,
        out="results_g14_e2e_pilot"
    )
    for row in rows
    if row["alpha"] == 0.8
    and row["seed"] == 11
    and row["shots"] == 1024
    and row["p1"] == 1e-3
    and row["p2"] == 1e-2
]

assert len(pilot) == 8

write_manifest(
    "G14_e2e_pilot.jsonl",
    pilot
)

print("Quantum jobs:",len(rows))
print("Classical jobs:",len(classical))
print("Total main jobs:",len(all_rows))
print("Pilot jobs:",len(pilot))

