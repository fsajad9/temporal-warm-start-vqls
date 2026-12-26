import json
import csv
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results_g15_final")
OUT = Path("results_g15_analysis")
OUT.mkdir(exist_ok=True)

runs = [
    (p.parent, json.loads(p.read_text()))
    for p in ROOT.rglob("summary.json")
]

assert len(runs) == 63
assert all(r["success"] == 1 for _, r in runs)
assert all(r["newton_maxiter"] == 200 for _, r in runs)
assert all(r["fallbacks"] == 0 for _, r in runs)
assert all(
    r["steps_completed"] == r["steps_requested"]
    for _, r in runs
)

keys = [
    (r["dim"], r["eta"], r["method"])
    for _, r in runs
]
assert len(set(keys)) == 63

refs = {}

for folder, r in runs:
    if r["method"] == "direct":
        with np.load(folder/"trajectory.npz") as data:
            refs[r["dim"]] = (
                data["time"].copy(),
                data["states"].copy()
            )

assert len(refs) == 9

rows = []

for folder, r in runs:

    r = dict(r)

    with np.load(folder/"trajectory.npz") as data:
        time = data["time"]
        y = data["states"]

    tref, yref = refs[r["dim"]]

    assert y.shape == yref.shape
    assert np.allclose(time, tref)
    assert np.all(np.isfinite(y))

    errors = np.linalg.norm(y-yref, axis=1)

    r["max_trajectory_error"] = float(errors.max())
    r["final_trajectory_error"] = float(errors[-1])

    r["relative_trajectory_error"] = float(
        errors.max() /
        max(np.linalg.norm(yref, axis=1).max(), 1e-30)
    )

    r["immediate_percent"] = (
        100*r["immediate_acceptances"] /
        max(r["newton_corrections"], 1)
    )

    logs = [
        json.loads(line)
        for line in
        (folder/"newton_log.jsonl").read_text().splitlines()
        if line.strip()
    ]

    rho = np.array([
        x["rho"] for x in logs
        if x.get("accepted") and x.get("rho") is not None
    ], dtype=float)

    contraction = np.array([
        x["nonlinear_residual_after"] /
        x["nonlinear_residual"]
        for x in logs
        if x.get("line_search_accepted")
        and x["nonlinear_residual"] > 0
    ], dtype=float)

    if len(rho):
        assert np.all(np.isfinite(rho))

        limit = (
            1e-8 if r["method"] == "direct"
            else r["eta"]
        )

        assert rho.max() <= limit + 1e-12

    r["mean_linear_rho"] = (
        float(rho.mean()) if len(rho) else None
    )
    r["median_linear_rho"] = (
        float(np.median(rho)) if len(rho) else None
    )
    r["max_linear_rho"] = (
        float(rho.max()) if len(rho) else None
    )

    r["mean_newton_contraction"] = (
        float(contraction.mean())
        if len(contraction) else None
    )

    r["matvecs_per_correction"] = (
        r["total_matvecs"] /
        max(r["newton_corrections"], 1)
    )

    r["gmres_iterations_per_correction"] = (
        r["gmres_iterations"] /
        max(r["newton_corrections"], 1)
    )

    rows.append(r)

rows.sort(
    key=lambda r: (r["dim"], r["eta"], r["method"])
)

def save_csv(name, data):
    if not data:
        return

    fields = sorted(
        set().union(*(r.keys() for r in data))
    )

    with (OUT/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)

save_csv("all_runs.csv", rows)

dims = sorted(set(r["dim"] for r in rows))

methods = [
    "gmres_zero",
    "gmres_sequential",
    "gmres_temporal"
]

lookup = {
    (r["dim"], r["eta"], r["method"]): r
    for r in rows
}

metrics = [
    "newton_corrections",
    "gmres_iterations",
    "gmres_matvecs",
    "scaling_matvecs",
    "verification_matvecs",
    "total_matvecs",
    "linear_runtime_seconds",
    "runtime_seconds",
    "max_trajectory_error",
    "relative_trajectory_error"
]

comparisons = []

for d in dims:
    for eta in [0.5, 0.9]:

        t = lookup[d, eta, "gmres_temporal"]

        for baseline in [
            "gmres_zero",
            "gmres_sequential"
        ]:

            b = lookup[d, eta, baseline]

            record = dict(
                dim=d,
                eta=eta,
                baseline=baseline
            )

            for key in metrics:

                record["baseline_"+key] = b[key]
                record["temporal_"+key] = t[key]

                record["reduction_"+key] = (
                    100*(1-t[key]/b[key])
                    if b[key] > 0 else None
                )

            comparisons.append(record)

save_csv("paired_comparisons.csv", comparisons)

aggregates = []

for eta in [0.5, 0.9]:
    for baseline in [
        "gmres_zero",
        "gmres_sequential"
    ]:

        group = [
            r for r in comparisons
            if r["eta"] == eta
            and r["baseline"] == baseline
        ]

        for key in metrics:

            values = [
                r["reduction_"+key]
                for r in group
                if r["reduction_"+key] is not None
            ]

            if not values:
                continue

            bsum = sum(
                r["baseline_"+key] for r in group
            )
            tsum = sum(
                r["temporal_"+key] for r in group
            )

            aggregates.append(dict(
                eta=eta,
                baseline=baseline,
                metric=key,
                mean_reduction=float(np.mean(values)),
                median_reduction=float(np.median(values)),
                aggregate_reduction=(
                    100*(1-tsum/bsum)
                    if bsum > 0 else None
                ),
                wins=sum(v > 0 for v in values),
                ties=sum(v == 0 for v in values),
                losses=sum(v < 0 for v in values),
                comparisons=len(values)
            ))

save_csv("aggregate_comparisons.csv", aggregates)

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "pdf.fonttype": 42
})

labels = {
    "gmres_zero": "Zero",
    "gmres_sequential": "Sequential",
    "gmres_temporal": "Temporal"
}

styles = {
    "gmres_zero": ("o", "-"),
    "gmres_sequential": ("s", "--"),
    "gmres_temporal": ("^", "-.")
}

plot_metrics = {
    "newton_corrections": "Newton corrections",
    "gmres_iterations": "GMRES iterations",
    "total_matvecs": "Total matrix-vector products",
    "runtime_seconds": "Total runtime (s)",
    "linear_runtime_seconds": "Linear solver runtime (s)",
    "immediate_percent": "Immediate acceptance (%)",
    "mean_linear_rho": "Mean relative linear residual",
    "mean_newton_contraction": "Mean Newton contraction",
    "max_trajectory_error": "Maximum trajectory error"
}

for key, ylabel in plot_metrics.items():

    fig, axes = plt.subplots(
        1, 2, figsize=(9, 3.6)
    )

    for ax, eta in zip(axes, [0.5, 0.9]):

        for method in methods:

            vals = [
                lookup[d, eta, method][key]
                for d in dims
            ]

            marker, ls = styles[method]

            ax.plot(
                dims, vals,
                marker=marker,
                linestyle=ls,
                linewidth=1.5,
                markersize=4,
                label=labels[method]
            )

        ax.set_xscale("log", base=2)

        if key in [
            "newton_corrections",
            "gmres_iterations",
            "total_matvecs",
            "runtime_seconds",
            "linear_runtime_seconds",
            "max_trajectory_error"
        ]:
            ax.set_yscale("log")

        ax.set_xticks(dims)
        ax.set_xticklabels(
            dims, rotation=45
        )

        ax.set_xlabel("Spatial dimension")
        ax.set_ylabel(ylabel)
        ax.set_title(rf"$\eta={eta}$")
        ax.grid(True, alpha=0.25)
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUT/f"{key}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

# Matvec cost decomposition
for eta in [0.5, 0.9]:

    fig, axes = plt.subplots(
        1, 3, figsize=(12, 3.8),
        sharey=True
    )

    for ax, method in zip(axes, methods):

        bottom = np.zeros(len(dims))

        for key, label in [
            ("gmres_matvecs", "GMRES"),
            ("scaling_matvecs", "Scaling"),
            ("verification_matvecs", "Verification")
        ]:

            values = np.array([
                lookup[d, eta, method][key]
                for d in dims
            ])

            ax.bar(
                np.arange(len(dims)),
                values,
                bottom=bottom,
                label=label
            )

            bottom += values

        totals = np.array([
            lookup[d, eta, method]["total_matvecs"]
            for d in dims
        ])

        assert np.all(bottom == totals)

        ax.set_xticks(np.arange(len(dims)))
        ax.set_xticklabels(dims, rotation=45)
        ax.set_xlabel("Spatial dimension")
        ax.set_title(labels[method])
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("Matrix-vector products")
    axes[-1].legend()

    fig.tight_layout()

    fig.savefig(
        OUT/f"matvec_breakdown_eta{eta:g}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

print("="*100)
print("G15 FINAL SCIENTIFIC VALIDATION")
print("="*100)

print("Total runs:", len(rows))
print("Successful:", sum(r["success"] for r in rows))
print("Fallbacks:", sum(r["fallbacks"] for r in rows))
print("Failed corrections:", sum(
    r["failed_corrections"] for r in rows
))
print("Step retries:", sum(
    r["step_retries"] for r in rows
))
print("Line search failures:", sum(
    r["line_search_failures"] for r in rows
))
print("Maximum nonlinear residual:", max(
    r["max_nonlinear_residual"] for r in rows
))
print("Maximum trajectory error:", max(
    r["max_trajectory_error"] for r in rows
))
print("Maximum relative trajectory error:", max(
    r["relative_trajectory_error"] for r in rows
))

print("\nFINAL PERFORMANCE TABLE")

print(
    f"{'Dim':>5} {'Eta':>5} {'Method':<20}"
    f" {'Newton':>8} {'GMRES':>8}"
    f" {'Matvecs':>9} {'Immediate%':>11}"
    f" {'Rho':>10} {'Error':>12}"
    f" {'Time(s)':>10}"
)

for r in rows:

    print(
        f"{r['dim']:5d} "
        f"{r['eta']:5.2f} "
        f"{r['method']:20s} "
        f"{r['newton_corrections']:8d} "
        f"{r['gmres_iterations']:8d} "
        f"{r['total_matvecs']:9d} "
        f"{r['immediate_percent']:11.2f} "
        f"{r['mean_linear_rho']:10.4e} "
        f"{r['max_trajectory_error']:12.4e} "
        f"{r['runtime_seconds']:10.4f}"
    )

print("\nAGGREGATE TEMPORAL REDUCTIONS")
print("Positive = improvement; negative = increase")

for r in aggregates:

    if r["metric"] not in [
        "newton_corrections",
        "gmres_iterations",
        "total_matvecs",
        "runtime_seconds",
        "linear_runtime_seconds"
    ]:
        continue

    print(
        f"eta={r['eta']} "
        f"vs {r['baseline']:20s} "
        f"{r['metric']:25s} "
        f"mean={r['mean_reduction']:9.3f}% "
        f"aggregate={r['aggregate_reduction']:9.3f}% "
        f"wins={r['wins']}/{r['comparisons']}"
    )

print("\nSaved analysis:", OUT)

