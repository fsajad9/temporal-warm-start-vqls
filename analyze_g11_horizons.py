import csv
import numpy as np
from pathlib import Path

OUT = Path("results_g11")

with open(OUT / "g11_errors.csv") as f:
    rows = list(csv.DictReader(f))

rows = [
    r for r in rows
    if r["root"] == "results_v4"
    and np.isclose(float(r["h"]), 0.02)
    and int(r["N"]) == 2000
    and float(r["noise"]) == 0
    and r["method"] in ["F90", "FT90"]
]

horizons = [1, 2, 5, 10, 20, 30, 40]
results = []

def load(path):
    with np.load(path) as a:
        return a["time"], a["states"]

for r in rows:

    t, yq = load(r["quantum_path"])
    tc, yc = load(r["classical_path"])
    tr, yr = load(r["reference_path"])

    assert np.allclose(t, tc)
    assert np.allclose(t, tr)

    if not (
        np.allclose(yq[0], yc[0], atol=1e-12, rtol=0)
        and np.allclose(yc[0], yr[0], atol=1e-12, rtol=0)
    ):
        raise ValueError("Initial condition mismatch")

    e_disc = np.linalg.norm(yc - yr, axis=1)
    e_solver = np.linalg.norm(yq - yc, axis=1)
    e_total = np.linalg.norm(yq - yr, axis=1)

    for T in horizons:

        if T > t[-1] + 1e-10:
            continue

        mask = t <= T + 1e-10

        d = np.max(e_disc[mask])
        s = np.max(e_solver[mask])
        a = np.max(e_total[mask])

        results.append({
            "scheme": r["scheme"],
            "method": r["method"],
            "seed": r["seed"],
            "T": T,
            "E_disc": d,
            "E_solver": s,
            "E_total": a,
            "ratio": s / d if d > 0 else np.nan
        })

with open(OUT / "g11_horizon_errors.csv", "w",
          newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )
    writer.writeheader()
    writer.writerows(results)

print("\nINITIAL CONDITIONS: MATCHED")
print("\nTIME-HORIZON ERROR ANALYSIS")

for scheme in ["BDF1", "BDF2"]:

    print("\n", scheme)
    print(
        f"{'T':>4} {'E_disc':>12}"
        f" {'F90_error':>12} {'FT90_error':>12}"
        f" {'FT90_ratio':>12}"
    )

    for T in horizons:

        base = [
            r for r in results
            if r["scheme"] == scheme
            and r["method"] == "F90"
            and r["T"] == T
        ]

        prop = [
            r for r in results
            if r["scheme"] == scheme
            and r["method"] == "FT90"
            and r["T"] == T
        ]

        if not base or not prop:
            continue

        d = np.mean([r["E_disc"] for r in prop])
        b = np.mean([r["E_solver"] for r in base])
        p = np.mean([r["E_solver"] for r in prop])
        ratio = np.mean([r["ratio"] for r in prop])

        print(
            f"{T:4d} {d:12.4e} {b:12.4e}"
            f" {p:12.4e} {ratio:12.4e}"
        )

print("\nSaved:", OUT / "g11_horizon_errors.csv")
