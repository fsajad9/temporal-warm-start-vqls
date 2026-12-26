from pathlib import Path
import re
import csv
import numpy as np

ROOTS = [
    Path("results_v4"),
    Path("results_v5"),
    Path("results_g89"),
    Path("results_g10"),
]

OUT = Path("results_g11")
OUT.mkdir(exist_ok=True)

pattern = re.compile(
    r"financial_(BDF1|BDF2)_alpha([^_]+)"
    r"_h([^_]+)_N(\d+)_p([^_]+)"
    r"_(.+)_seed(\d+)$"
)

def load_npz(path):
    with np.load(path) as data:
        t = np.asarray(data["time"], dtype=float)
        y = np.asarray(data["states"], dtype=float)

    if len(t) != len(y):
        raise ValueError("Invalid trajectory length")

    if not np.all(np.isfinite(y)):
        raise ValueError("Non-finite trajectory")

    return t, y

def same_grid(t1, t2):
    return (
        t1.shape == t2.shape
        and np.allclose(t1, t2, rtol=1e-10, atol=1e-12)
    )

def max_error(y1, y2):
    if y1.shape != y2.shape:
        raise ValueError("State shape mismatch")
    return float(np.max(
        np.linalg.norm(y1 - y2, axis=1)
    ))

runs = []
classical = {}
skipped = []

# Discover existing trajectories
for root in ROOTS:
    if not root.exists():
        continue

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue

        m = pattern.fullmatch(folder.name)

        if m is None:
            continue

        scheme, alpha, h, N, noise, method, seed = m.groups()

        key = (
            scheme,
            float(alpha),
            float(h),
            int(N),
        )

        paths = sorted(folder.rglob("trajectory.npz"))

        if len(paths) != 1:
            skipped.append(
                (str(folder), f"Trajectory count: {len(paths)}")
            )
            continue

        run = {
            "root": root.name,
            "folder": folder,
            "path": paths[0],
            "key": key,
            "scheme": scheme,
            "alpha": float(alpha),
            "h": float(h),
            "N": int(N),
            "noise": float(noise),
            "method": method,
            "seed": int(seed),
        }

        if method.upper() == "CLASSICAL":
            classical.setdefault(key, []).append(run)
        else:
            runs.append(run)

print("Quantum trajectories:", len(runs))
print("Classical configurations:", len(classical))

rows = []

for run in runs:

    try:
        candidates = classical.get(run["key"], [])

        if not candidates:
            raise ValueError("No matching classical trajectory")

        tq, yq = load_npz(run["path"])

        if len(tq) != run["N"] + 1:
            raise ValueError("Incomplete quantum trajectory")

        # Prefer a classical run from the same result group.
        candidates = sorted(
            candidates,
            key=lambda c: c["root"] != run["root"]
        )

        selected = None

        for c in candidates:
            tc, yc = load_npz(c["path"])

            if same_grid(tq, tc) and yq.shape == yc.shape:
                selected = c
                break

        if selected is None:
            raise ValueError("No matching classical time grid")

        ref_paths = [
            selected["folder"] / "reference_DOP853.npz",
            run["folder"] / "reference_DOP853.npz",
        ]

        ref_path = next(
            (p for p in ref_paths if p.exists()),
            None
        )

        if ref_path is None:
            raise ValueError("DOP853 reference not found")

        tr, yr = load_npz(ref_path)

        if not same_grid(tq, tr):
            raise ValueError("Reference time grid mismatch")

        E_disc = max_error(yc, yr)
        E_solver = max_error(yq, yc)
        E_total = max_error(yq, yr)

        ratio = (
            E_solver / E_disc
            if E_disc > 0 else np.nan
        )

        triangle_ok = (
            E_total <= E_disc + E_solver + 1e-12
        )

        rows.append({
            "root": run["root"],
            "scheme": run["scheme"],
            "h": run["h"],
            "N": run["N"],
            "T": float(tq[-1] - tq[0]),
            "noise": run["noise"],
            "method": run["method"],
            "seed": run["seed"],
            "E_disc": E_disc,
            "E_solver": E_solver,
            "E_total": E_total,
            "error_ratio": ratio,
            "triangle_ok": triangle_ok,
            "quantum_path": str(run["path"]),
            "classical_path": str(selected["path"]),
            "reference_path": str(ref_path),
        })

    except Exception as exc:
        skipped.append(
            (str(run["folder"]), str(exc))
        )

if not rows:
    raise RuntimeError("No valid comparisons found")

with open(OUT / "g11_errors.csv", "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)

with open(OUT / "g11_skipped.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["folder", "reason"])
    writer.writerows(skipped)

# Principal G1 financial experiments
main = [
    r for r in rows
    if r["root"] == "results_v4"
    and r["noise"] == 0
    and np.isclose(r["h"], 0.02)
    and r["N"] == 2000
    and r["method"] in [
        "F90", "FT90", "A4", "AT4", "C01", "CT01"
    ]
]

summary = []

print("\n" + "=" * 100)
print("G1 FINANCIAL ACCURACY ANALYSIS")
print("=" * 100)

print(
    f"{'Scheme':<8} {'Method':<8} {'Runs':>5}"
    f" {'E_disc':>12} {'E_solver':>12}"
    f" {'E_total':>12} {'Ratio':>12}"
)

for scheme in ["BDF1", "BDF2"]:
    for method in [
        "F90", "FT90", "A4", "AT4", "C01", "CT01"
    ]:

        group = [
            r for r in main
            if r["scheme"] == scheme
            and r["method"] == method
        ]

        if not group:
            continue

        s = {
            "scheme": scheme,
            "method": method,
            "runs": len(group),
        }

        for metric in [
            "E_disc", "E_solver", "E_total", "error_ratio"
        ]:
            a = np.array(
                [r[metric] for r in group],
                dtype=float
            )

            s[metric + "_mean"] = np.mean(a)
            s[metric + "_median"] = np.median(a)
            s[metric + "_std"] = (
                np.std(a, ddof=1)
                if len(a) > 1 else np.nan
            )
            s[metric + "_max"] = np.max(a)
            s[metric + "_q25"] = np.quantile(a, 0.25)
            s[metric + "_q75"] = np.quantile(a, 0.75)

        s["ratio_below_0.1_pct"] = 100 * np.mean([
            r["error_ratio"] < 0.1 for r in group
        ])

        s["ratio_below_1_pct"] = 100 * np.mean([
            r["error_ratio"] < 1 for r in group
        ])

        summary.append(s)

        print(
            f"{scheme:<8} {method:<8} {len(group):>5}"
            f" {s['E_disc_mean']:>12.4e}"
            f" {s['E_solver_mean']:>12.4e}"
            f" {s['E_total_mean']:>12.4e}"
            f" {s['error_ratio_mean']:>12.4e}"
        )

if summary:
    with open(
        OUT / "g11_main_summary.csv", "w", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(summary[0].keys())
        )
        writer.writeheader()
        writer.writerows(summary)

print("\nValid comparisons:", len(rows))
print("Principal G1 comparisons:", len(main))
print("Skipped:", len(skipped))
print("Triangle inequality violations:",
      sum(not r["triangle_ok"] for r in rows))

print("\nOutput files:")
for p in sorted(OUT.glob("*.csv")):
    print(p)

