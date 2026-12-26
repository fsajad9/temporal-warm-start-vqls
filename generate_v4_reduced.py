import itertools
import json
from pathlib import Path
from collections import Counter

# =====================================================
# Global experimental settings
# =====================================================

SEEDS10 = [11,23,37,42,59,71,83,97,123,2026]
SEEDS5 = SEEDS10[:5]
SEEDS3 = SEEDS10[:3]

H_BASE = 0.02

HS = [0.005,0.01,0.02,0.04]

NOISES = [0.0001,0.001,0.01]

ETAS = [0.3,0.5,0.7,0.8,0.9]

PROBLEMS = [
    ("stiff","BDF1",1000,1.0),
    ("stiff","BDF2",1000,1.0),
    ("financial","BDF1",2000,1.0),
    ("financial","BDF2",2000,1.0),
    ("financial","GL",2000,0.8)
]

# =====================================================
# Method configurations
# =====================================================

def fixed_method(eta, temporal=False):

    return dict(
        name=f"{'FT' if temporal else 'F'}{round(100*eta)}",
        method="fixed_temporal" if temporal else "fixed",
        fixed_eta=eta,
        eta_min=0.01,
        eta_max=0.3,
        eta_c=0.5,
        eta_gamma=0.5,
        exploration=0.5
    )


def adaptive_method(temporal=False):

    return dict(
        name="AT4" if temporal else "A4",
        method="adaptive_temporal" if temporal else "adaptive",
        fixed_eta=0.05,
        eta_min=0.02,
        eta_max=0.3,
        eta_c=0.9,
        eta_gamma=0.25,
        exploration=0.5
    )


def cost_method(temporal=False):

    return dict(
        name="CT01" if temporal else "C01",
        method="cost_aware_temporal" if temporal else "cost_aware",
        fixed_eta=0.05,
        eta_min=0.01,
        eta_max=0.9,
        eta_c=0.5,
        eta_gamma=0.5,
        exploration=0.1
    )


METHODS = [
    fixed_method(0.9,False),
    fixed_method(0.9,True),
    adaptive_method(False),
    adaptive_method(True),
    cost_method(False),
    cost_method(True)
]

MAIN_PAIR = [
    fixed_method(0.9,False),
    fixed_method(0.9,True)
]

jobs = []

# =====================================================
# Job construction
# =====================================================

def add_job(group,problem,h,noise,seed,method):

    model,scheme,N,alpha = problem

    job = dict(
        id=len(jobs),
        group=group,
        model=model,
        scheme=scheme,
        N=N,
        h=h,
        T=round(N*h,12),
        alpha=alpha,
        noise=noise,
        seed=seed,
        layers=3,
        **method
    )

    jobs.append(job)


# =====================================================
# GROUP 1: Main algorithm comparison
# 5 problems x 6 methods x 10 seeds = 300
# =====================================================

for problem,method,seed in itertools.product(
    PROBLEMS,METHODS,SEEDS10
):

    add_job(
        "G1_main",
        problem,
        H_BASE,
        0.0,
        seed,
        method
    )


# =====================================================
# GROUP 2: Step-size sensitivity
# 5 problems x 2 methods x 3 h x 3 seeds = 90
# =====================================================

for problem,method,h,seed in itertools.product(
    PROBLEMS,
    MAIN_PAIR,
    [0.005,0.01,0.04],
    SEEDS3
):

    add_job(
        "G2_stepsize",
        problem,
        h,
        0.0,
        seed,
        method
    )


# =====================================================
# GROUP 3: Quantum noise robustness
# 5 problems x 2 methods x 3 noises x 5 seeds = 150
# =====================================================

for problem,method,noise,seed in itertools.product(
    PROBLEMS,
    MAIN_PAIR,
    NOISES,
    SEEDS5
):

    add_job(
        "G3_noise",
        problem,
        H_BASE,
        noise,
        seed,
        method
    )


# =====================================================
# GROUP 4: Forcing tolerance sensitivity
# 2 problems x 2 methods x 4 etas x 5 seeds = 80
# =====================================================

TOL_PROBLEMS = [
    ("stiff","BDF2",1000,1.0),
    ("financial","BDF2",2000,1.0)
]

for problem,eta,temporal,seed in itertools.product(
    TOL_PROBLEMS,
    [0.3,0.5,0.7,0.8],
    [False,True],
    SEEDS5
):

    add_job(
        "G4_tolerance",
        problem,
        H_BASE,
        0.0,
        seed,
        fixed_method(eta,temporal)
    )


# =====================================================
# GROUP 5: Fractional-order sensitivity
# 2 alphas x 6 methods x 5 seeds = 60
# =====================================================

for alpha,method,seed in itertools.product(
    [0.7,0.9],
    METHODS,
    SEEDS5
):

    problem = ("financial","GL",2000,alpha)

    add_job(
        "G5_fractional",
        problem,
        H_BASE,
        0.0,
        seed,
        method
    )


# =====================================================
# Validation
# =====================================================

assert len(jobs) == 680, len(jobs)

keys = [
    (
        j["model"],
        j["scheme"],
        j["alpha"],
        j["h"],
        j["N"],
        j["noise"],
        j["name"],
        j["seed"]
    )
    for j in jobs
]

assert len(set(keys)) == len(keys), "Duplicate experiments"

assert all(
    j["N"] >= 1000
    for j in jobs
)

assert all(
    j["N"] == 2000
    for j in jobs
    if j["model"] == "financial"
)

assert sum(
    j["scheme"] == "GL"
    for j in jobs
) == 168


# =====================================================
# Write manifests
# =====================================================

root = Path("manifests_v4_reduced")
root.mkdir(exist_ok=True)

def write_manifest(name,records):

    path = root / f"{name}.jsonl"

    with path.open("w") as f:

        for j in records:

            f.write(json.dumps(j)+"\n")

    print(f"{name:25s}: {len(records):4d}")


write_manifest("all",jobs)

groups = sorted(set(j["group"] for j in jobs))

for group in groups:

    write_manifest(
        group,
        [j for j in jobs if j["group"] == group]
    )


# =====================================================
# Independent classical references
# =====================================================

reference_keys = sorted(set(
    (
        j["model"],
        j["scheme"],
        j["N"],
        j["alpha"],
        j["h"]
    )
    for j in jobs
))

refs = []

for i,key in enumerate(reference_keys):

    model,scheme,N,alpha,h = key

    refs.append(dict(
        id=f"ref_{i}",
        group="classical",
        model=model,
        scheme=scheme,
        N=N,
        alpha=alpha,
        h=h,
        T=round(N*h,12),
        noise=0.0,
        seed=11,
        layers=3,
        name="CLASSICAL",
        method="classical",
        fixed_eta=0.05,
        eta_min=0.01,
        eta_max=0.3,
        eta_c=0.5,
        eta_gamma=0.5,
        exploration=0.5
    ))

assert len(refs) == 22

write_manifest("classical",refs)


# =====================================================
# Smoke tests
# 5 problems x 6 methods x 2 noise levels = 60
# =====================================================

smoke = []

for problem,method,noise in itertools.product(
    PROBLEMS,
    METHODS,
    [0.0,0.01]
):

    model,scheme,_,alpha = problem

    smoke.append(dict(
        id=f"smoke_{len(smoke)}",
        group="smoke",
        model=model,
        scheme=scheme,
        N=20,
        h=H_BASE,
        T=round(20*H_BASE,12),
        alpha=alpha,
        noise=noise,
        seed=11,
        layers=3,
        **method
    ))

assert len(smoke) == 60

write_manifest("smoke",smoke)


# =====================================================
# Experimental summary
# =====================================================

print("\n"+"="*65)
print("REDUCED EXPERIMENTAL DESIGN")
print("="*65)

print("Quantum experiments :",len(jobs))
print("Classical references:",len(refs))
print("Smoke tests         :",len(smoke))

print("Fractional runs     :",sum(
    j["scheme"] == "GL" for j in jobs
))

print("Noisy runs          :",sum(
    j["noise"] > 0 for j in jobs
))

print("Total time steps    :",sum(
    j["N"] for j in jobs
))

print("\nExperiments by model and scheme:")

for key,count in sorted(Counter(
    (j["model"],j["scheme"])
    for j in jobs
).items()):

    print(key,count)

print("="*65)
