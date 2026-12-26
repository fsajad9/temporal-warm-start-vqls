import numpy as np
import csv
import re
from pathlib import Path
from collections import defaultdict

OUT = Path("results_g11")
REF = OUT / "gl_references"

ALPHAS = [0.7, 0.8, 0.9]
LEVELS = [2000, 4000, 8000, 16000, 32000, 64000, 128000]
HORIZONS = [1, 2, 5, 10, 20, 30, 40]

ROOTS = [
    Path("results_v4"),
    Path("results_v5"),
    Path("results_g89"),
    Path("results_g10"),
]

def load(path):
    with np.load(path) as a:
        t = np.asarray(a["time"], dtype=float)
        y = np.asarray(a["states"], dtype=float)

    if y.shape != (len(t), 3):
        raise ValueError("Invalid state shape")

    if not np.all(np.isfinite(y)):
        raise ValueError("Non-finite states")

    return t, y

def error(a, b):
    return float(np.max(
        np.linalg.norm(a-b, axis=1)
    ))

def same_grid(a, b):
    return (
        a.shape == b.shape
        and np.allclose(a, b, atol=1e-12, rtol=1e-10)
    )

def write_csv(name, rows):
    if not rows:
        return

    with open(OUT/name, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

# ==========================================
# 1. Load refined classical solutions
# ==========================================

refs = {}

for alpha in ALPHAS:
    for N in LEVELS:
        refs[alpha, N] = load(
            REF/f"GL_alpha{alpha}_N{N}.npz"
        )

# ==========================================
# 2. Grid convergence
# ==========================================

convergence = []

for alpha in ALPHAS:

    print(f"\nGRID CONVERGENCE: alpha={alpha}")

    print(
        f"{'N':>8} {'h':>10}"
        f" {'D_h(T=40)':>16} {'p_obs':>10}"
    )

    for T in HORIZONS:

        differences = []

        for N in LEVELS[:-1]:

            tc, yc = refs[alpha, N]
            tf, yf = refs[alpha, 2*N]

            assert same_grid(tc, tf[::2])

            mask = tc <= T + 1e-12

            D = error(
                yc[mask],
                yf[::2][mask]
            )

            differences.append(D)

        for i, N in enumerate(LEVELS[:-1]):

            D = differences[i]

            p = (
                np.log2(D/differences[i+1])
                if i+1 < len(differences)
                and D > 0
                and differences[i+1] > 0
                else np.nan
            )

            convergence.append({
                "alpha": alpha,
                "T": T,
                "N": N,
                "h": 40.0/N,
                "D_h": D,
                "p_obs": p
            })

            if T == 40:
                print(
                    f"{N:8d} {40/N:10.6f}"
                    f" {D:16.6e} {p:10.4f}"
                )

write_csv(
    "g11_gl_convergence.csv",
    convergence
)

# ==========================================
# 3. Discover original GL trajectories
# ==========================================

pattern = re.compile(
    r"financial_GL_alpha([^_]+)"
    r"_h([^_]+)_N(\d+)_p([^_]+)"
    r"_(.+)_seed(\d+)$"
)

runs = []
skipped = []

for root in ROOTS:

    if not root.exists():
        continue

    for folder in sorted(root.iterdir()):

        if not folder.is_dir():
            continue

        m = pattern.fullmatch(folder.name)

        if m is None:
            continue

        alpha, h, N, noise, method, seed = m.groups()

        alpha = float(alpha)
        h = float(h)
        N = int(N)

        if (
            alpha not in ALPHAS
            or N != 2000
            or not np.isclose(h, 0.02)
        ):
            continue

        paths = sorted(folder.rglob("trajectory.npz"))

        if len(paths) != 1:
            skipped.append({
                "folder": str(folder),
                "reason": f"Trajectory count={len(paths)}"
            })
            continue

        runs.append({
            "root": root.name,
            "folder": str(folder),
            "path": paths[0],
            "alpha": alpha,
            "noise": float(noise),
            "method": method,
            "seed": int(seed)
        })

print("\nDiscovered GL trajectories:", len(runs))

# ==========================================
# 4. Validate new same-grid classical solution
# ==========================================

validation = []

print("\nSAME-GRID CLASSICAL VALIDATION")

for run in runs:

    if run["method"].upper() != "CLASSICAL":
        continue

    alpha = run["alpha"]

    t, y = load(run["path"])
    tc, yc = refs[alpha, 2000]

    if not same_grid(t, tc):
        skipped.append({
            "folder": run["folder"],
            "reason": "Classical time grid mismatch"
        })
        continue

    D = error(y, yc)

    validation.append({
        "alpha": alpha,
        "root": run["root"],
        "path": str(run["path"]),
        "same_grid_difference": D
    })

    print(
        f"alpha={alpha}, "
        f"root={run['root']}, "
        f"difference={D:.6e}"
    )

write_csv(
    "g11_gl_classical_validation.csv",
    validation
)

# ==========================================
# 5. Compare quantum trajectories
# ==========================================

rows = []

for run in runs:

    if run["method"].upper() == "CLASSICAL":
        continue

    try:

        alpha = run["alpha"]

        t, yq = load(run["path"])
        tc, yc = refs[alpha, 2000]

        tf, yf = refs[alpha, 128000]
        tm, ym = refs[alpha, 64000]

        # Restrict fine solutions to coarse grid
        yr = yf[::64]
        ym_coarse = ym[::32]

        if not (
            same_grid(t, tc)
            and same_grid(t, tf[::64])
            and same_grid(t, tm[::32])
        ):
            raise ValueError("Time grid mismatch")

        if not np.allclose(
            yq[0], yc[0], atol=1e-12, rtol=0
        ):
            raise ValueError("Initial condition mismatch")

        for T in HORIZONS:

            mask = t <= T + 1e-12

            E_disc = error(
                yc[mask], yr[mask]
            )

            E_solver = error(
                yq[mask], yc[mask]
            )

            E_total = error(
                yq[mask], yr[mask]
            )

            E_ref = error(
                ym_coarse[mask], yr[mask]
            )

            rows.append({
                "root": run["root"],
                "alpha": alpha,
                "noise": run["noise"],
                "method": run["method"],
                "seed": run["seed"],
                "T": T,
                "E_disc_est": E_disc,
                "E_solver": E_solver,
                "E_total_est": E_total,
                "reference_difference": E_ref,
                "error_ratio": (
                    E_solver/E_disc
                    if E_disc > 0 else np.nan
                ),
                "reference_ratio": (
                    E_ref/E_disc
                    if E_disc > 0 else np.nan
                ),
                "triangle_ok": (
                    E_total <= E_disc+E_solver+1e-12
                ),
                "path": str(run["path"])
            })

    except Exception as exc:

        skipped.append({
            "folder": run["folder"],
            "reason": str(exc)
        })

write_csv("g11_gl_errors.csv", rows)
write_csv("g11_gl_skipped.csv", skipped)

# ==========================================
# 6. Statistical summary
# ==========================================

groups = defaultdict(list)

METHODS = [
    "F90", "FT90",
    "A4", "AT4",
    "C01", "CT01"
]

for r in rows:

    if (
        r["root"] == "results_v4"
        and r["noise"] == 0
        and r["method"] in METHODS
    ):

        key = (
            r["alpha"],
            r["method"],
            r["T"]
        )

        groups[key].append(r)

summary = []

for key, group in sorted(groups.items()):

    alpha, method, T = key

    s = {
        "alpha": alpha,
        "method": method,
        "T": T,
        "runs": len(group)
    }

    for metric in [
        "E_disc_est",
        "E_solver",
        "E_total_est",
        "reference_difference",
        "error_ratio",
        "reference_ratio"
    ]:

        a = np.array([
            r[metric] for r in group
        ])

        s[metric+"_mean"] = np.mean(a)
        s[metric+"_median"] = np.median(a)
        s[metric+"_std"] = (
            np.std(a, ddof=1)
            if len(a) > 1 else np.nan
        )
        s[metric+"_max"] = np.max(a)

    summary.append(s)

write_csv("g11_gl_summary.csv", summary)

# ==========================================
# 7. Print principal results
# ==========================================

for alpha in ALPHAS:

    print(f"\nGL ACCURACY: alpha={alpha}, T=40")

    print(
        f"{'Method':<8} {'Runs':>5}"
        f" {'E_disc':>12}"
        f" {'E_solver':>12}"
        f" {'E_total':>12}"
        f" {'Mean ratio':>12}"
        f" {'Max ratio':>12}"
    )

    for method in METHODS:

        matches = [
            s for s in summary
            if s["alpha"] == alpha
            and s["method"] == method
            and s["T"] == 40
        ]

        if not matches:
            continue

        s = matches[0]

        print(
            f"{method:<8} {s['runs']:5d}"
            f" {s['E_disc_est_mean']:12.4e}"
            f" {s['E_solver_mean']:12.4e}"
            f" {s['E_total_est_mean']:12.4e}"
            f" {s['error_ratio_mean']:12.4e}"
            f" {s['error_ratio_max']:12.4e}"
        )

    print("\nFT90 TIME-HORIZON ANALYSIS")

    print(
        f"{'T':>4} {'E_disc':>12}"
        f" {'E_solver':>12}"
        f" {'Mean ratio':>12}"
        f" {'Max ratio':>12}"
        f" {'Ref ratio':>12}"
    )

    for s in summary:

        if (
            s["alpha"] != alpha
            or s["method"] != "FT90"
        ):
            continue

        print(
            f"{s['T']:4d}"
            f" {s['E_disc_est_mean']:12.4e}"
            f" {s['E_solver_mean']:12.4e}"
            f" {s['error_ratio_mean']:12.4e}"
            f" {s['error_ratio_max']:12.4e}"
            f" {s['reference_ratio_mean']:12.4e}"
        )

print("\nTotal valid horizon comparisons:", len(rows))
print("Skipped:", len(skipped))
print(
    "Triangle violations:",
    sum(not r["triangle_ok"] for r in rows)
)

print("\nOutput files:")

for p in sorted(OUT.glob("g11_gl_*.csv")):
    print(p)

