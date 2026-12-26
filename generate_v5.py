import json
from pathlib import Path
from collections import Counter

out = Path("manifests_v5")
out.mkdir(exist_ok=True)

jobs = []

def add(group, model, scheme, h, T, alpha,
        seed, name, method, eta=0.9,
        noise=0.0):

    N = int(round(T / h))

    assert abs(N*h-T) < 1e-9

    jobs.append(dict(
        id=len(jobs),
        group=group,
        model=model,
        scheme=scheme,
        N=N,
        h=h,
        T=T,
        alpha=alpha,
        noise=noise,
        seed=seed,
        layers=3,
        name=name,
        method=method,
        fixed_eta=eta,
        eta_min=0.02,
        eta_max=0.3,
        eta_c=0.9,
        eta_gamma=0.25,
        exploration=0.1
    ))

# ==================================================
# G6: FIXED TIME HORIZON
# ==================================================

methods_g6 = [
    ("F90",  "fixed"),
    ("FT90", "fixed_temporal"),
    ("A4",   "adaptive"),
    ("AT4",  "adaptive_temporal")
]

for T in [10.0, 40.0]:

    for h in [0.005, 0.01, 0.02, 0.04]:

        for seed in [11, 23, 37]:

            for name, method in methods_g6:

                add(
                    "G6_fixed_horizon",
                    "financial", "BDF2",
                    h, T, 1.0,
                    seed, name, method
                )

        add(
            "G6_classical",
            "financial", "BDF2",
            h, T, 1.0,
            11, "CLASSICAL", "classical"
        )

# ==================================================
# G7: WARM-START COMPARISON
# ==================================================

problems = [
    ("stiff",     "BDF1", 1000, 1.0),
    ("stiff",     "BDF2", 1000, 1.0),
    ("financial", "BDF1", 2000, 1.0),
    ("financial", "BDF2", 2000, 1.0),
    ("financial", "GL",   2000, 0.8)
]

for model, scheme, N, alpha in problems:

    h = 0.02
    T = N*h

    for eta in [0.5, 0.9]:

        suffix = str(int(round(eta*100)))

        for seed in [11, 23, 37, 42, 59]:

            for prefix, method in [
                ("F",  "fixed"),
                ("FW", "fixed_warm"),
                ("FT", "fixed_temporal")
            ]:

                add(
                    "G7_warm_comparison",
                    model, scheme,
                    h, T, alpha,
                    seed,
                    prefix+suffix,
                    method,
                    eta=eta
                )

# ==================================================
# REMOVE DUPLICATE CONFIGURATIONS
# ==================================================

unique = {}

for j in jobs:

    key = (
        j["model"],
        j["scheme"],
        j["alpha"],
        j["h"],
        j["N"],
        j["noise"],
        j["name"],
        j["seed"]
    )

    if key not in unique:

        j["groups"] = [j["group"]]
        unique[key] = j

    else:

        unique[key]["groups"].append(j["group"])

all_jobs = list(unique.values())

for i, j in enumerate(all_jobs):
    j["id"] = i

def save(name, rows):

    path = out / f"{name}.jsonl"

    with path.open("w") as f:

        for j in rows:
            f.write(json.dumps(j)+"\n")

    print(f"{name:25s}: {len(rows):4d}")

# ==================================================
# SAVE MANIFESTS
# ==================================================

print("="*60)
print("V5 EXPERIMENT DESIGN")
print("="*60)

save("all", all_jobs)

for group in [
    "G6_fixed_horizon",
    "G6_classical",
    "G7_warm_comparison"
]:

    save(
        group,
        [j for j in all_jobs if j["group"] == group]
    )

# ==================================================
# SMOKE TESTS
# ==================================================

smoke = []

for model, scheme, N, alpha in problems:

    for prefix, method in [
        ("F", "fixed"),
        ("FW", "fixed_warm"),
        ("FT", "fixed_temporal")
    ]:

        j = dict(
            id=len(smoke),
            group="smoke",
            model=model,
            scheme=scheme,
            N=20,
            h=0.02,
            T=0.4,
            alpha=alpha,
            noise=0.0,
            seed=11,
            layers=3,
            name=prefix+"90",
            method=method,
            fixed_eta=0.9,
            eta_min=0.02,
            eta_max=0.3,
            eta_c=0.9,
            eta_gamma=0.25,
            exploration=0.1
        )

        smoke.append(j)

save("smoke", smoke)

print("="*60)
print("Unique main jobs:", len(all_jobs))
print("Duplicate jobs removed:", len(jobs)-len(all_jobs))
print("Total time steps:", sum(j["N"] for j in all_jobs))
print("="*60)
