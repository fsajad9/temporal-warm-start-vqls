import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results_g13")
OUT = Path("results_g13_analysis")
OUT.mkdir(exist_ok=True)

METHODS = [
    "classical",
    "F50", "FT50",
    "F90", "FT90"
]

REGULARITIES = ["smooth", "singular"]
ALPHAS = [0.7, 0.8, 0.9]

manifest = [
    json.loads(line)
    for line in Path(
        "manifests_g13/G13.jsonl"
    ).read_text().splitlines()
    if line.strip()
]

# =====================================================
# 1. Load and validate results
# =====================================================

records = []
trajectories = {}

for cfg in manifest:

    N = round(cfg["T"]/cfg["h"])
    h = cfg["T"]/N

    folder = ROOT / (
        f'{cfg["regularity"]}'
        f'_alpha{cfg["alpha"]:g}'
        f'_h{h:g}'
        f'_N{N}'
        f'_{cfg["method"]}'
        f'_seed{cfg["seed"]}'
    )

    s = json.loads(
        (folder/"summary.json").read_text()
    )

    assert s["success"] == 1
    assert s["steps_completed"] == N
    assert s["fallbacks"] == 0

    key = (
        cfg["regularity"],
        cfg["alpha"],
        h,
        cfg["method"],
        cfg["seed"]
    )

    assert key not in trajectories

    with np.load(folder/"trajectory.npz") as d:

        trajectories[key] = (
            d["time"].copy(),
            d["states"].copy(),
            d["exact_states"].copy()
        )

    records.append(s)

assert len(records) == 312

df = pd.DataFrame(records)

# =====================================================
# 2. Error decomposition
# =====================================================

errors = []

for s in records:

    reg = s["regularity"]
    alpha = s["alpha"]
    h = s["h"]
    method = s["method"]
    seed = s["seed"]

    t, Y, Ye = trajectories[
        reg, alpha, h, method, seed
    ]

    tc, Yc, Yec = trajectories[
        reg, alpha, h, "classical", 11
    ]

    assert np.allclose(t, tc)
    assert np.allclose(Ye, Yec)

    E_disc = np.linalg.norm(
        Yc-Ye, axis=1
    ).max()

    E_solver = np.linalg.norm(
        Y-Yc, axis=1
    ).max()

    E_total = np.linalg.norm(
        Y-Ye, axis=1
    ).max()

    assert E_total <= (
        E_disc+E_solver+1e-14
    )

    assert abs(E_total-E_disc) <= (
        E_solver+1e-14
    )

    expected_order = (
        1.0 if reg == "smooth"
        else alpha
    )

    errors.append({
        **s,
        "E_disc": E_disc,
        "E_solver": E_solver,
        "E_total": E_total,
        "error_ratio": E_solver/E_disc,
        "expected_order": expected_order,
        "immediate_rate": (
            s["immediate_acceptances"]
            / max(s["newton_corrections"],1)
        )
    })

df = pd.DataFrame(errors)

df.to_csv(
    OUT/"all_runs.csv",
    index=False
)

# =====================================================
# 3. Observed convergence orders
# =====================================================

orders = []

for key, g in df.groupby([
    "regularity",
    "alpha",
    "method",
    "seed"
]):

    reg, alpha, method, seed = key

    g = g.sort_values(
        "h", ascending=False
    ).reset_index(drop=True)

    assert len(g) == 4

    for i in range(len(g)-1):

        a = g.iloc[i]
        b = g.iloc[i+1]

        p = np.log(
            a.E_total/b.E_total
        )/np.log(a.h/b.h)

        orders.append({
            "regularity": reg,
            "alpha": alpha,
            "method": method,
            "seed": seed,
            "h_coarse": a.h,
            "h_fine": b.h,
            "E_coarse": a.E_total,
            "E_fine": b.E_total,
            "p_obs": p,
            "expected_order": (
                a.expected_order
            ),
            "order_difference": (
                p-a.expected_order
            )
        })

orders = pd.DataFrame(orders)

orders.to_csv(
    OUT/"convergence_orders.csv",
    index=False
)

order_summary = orders.groupby([
    "regularity",
    "alpha",
    "method",
    "h_coarse",
    "h_fine"
]).agg(
    runs=("p_obs","size"),
    p_mean=("p_obs","mean"),
    p_std=("p_obs","std"),
    p_min=("p_obs","min"),
    p_max=("p_obs","max"),
    expected_order=("expected_order","first")
).reset_index()

order_summary.to_csv(
    OUT/"convergence_summary.csv",
    index=False
)

# =====================================================
# 4. Accuracy summary
# =====================================================

accuracy = df.groupby([
    "regularity",
    "alpha",
    "h",
    "method"
]).agg(
    runs=("E_total","size"),
    E_disc=("E_disc","first"),
    E_total_mean=("E_total","mean"),
    E_total_std=("E_total","std"),
    E_solver_mean=("E_solver","mean"),
    E_solver_max=("E_solver","max"),
    ratio_mean=("error_ratio","mean"),
    ratio_max=("error_ratio","max")
).reset_index()

accuracy.to_csv(
    OUT/"accuracy_summary.csv",
    index=False
)

# =====================================================
# 5. Computational summary
# =====================================================

cost = df.groupby([
    "regularity",
    "alpha",
    "h",
    "method"
]).agg(
    runs=("seed","size"),
    calls_mean=(
        "quantum_measurement_calls","mean"
    ),
    calls_std=(
        "quantum_measurement_calls","std"
    ),
    calls_median=(
        "quantum_measurement_calls","median"
    ),
    runtime_mean=("runtime_seconds","mean"),
    newton_mean=("newton_corrections","mean"),
    updates_mean=("optimizer_steps","mean"),
    immediate_mean=("immediate_rate","mean")
).reset_index()

cost.to_csv(
    OUT/"computational_summary.csv",
    index=False
)

# =====================================================
# 6. Paired comparisons
# =====================================================

pair_keys = [
    "regularity",
    "alpha",
    "h",
    "seed"
]

metrics = [
    "quantum_measurement_calls",
    "runtime_seconds",
    "optimizer_steps",
    "newton_corrections"
]

pairs = []

for eta, base, proposed in [
    (0.5,"F50","FT50"),
    (0.9,"F90","FT90")
]:

    a = df[df.method == base]
    b = df[df.method == proposed]

    merged = a.merge(
        b,
        on=pair_keys,
        suffixes=("_base","_prop"),
        validate="one_to_one"
    )

    assert len(merged) == 72

    for _,r in merged.iterrows():

        row = {
            k:r[k] for k in pair_keys
        }

        row["eta"] = eta

        for metric in metrics:

            x = r[metric+"_base"]
            y = r[metric+"_prop"]

            row[metric+"_base"] = x
            row[metric+"_prop"] = y

            row[metric+"_reduction"] = (
                100*(1-y/x)
                if x > 0 else np.nan
            )

        row["immediate_base"] = (
            r["immediate_rate_base"]
        )

        row["immediate_prop"] = (
            r["immediate_rate_prop"]
        )

        pairs.append(row)

pairs = pd.DataFrame(pairs)

assert len(pairs) == 144

pairs.to_csv(
    OUT/"paired_runs.csv",
    index=False
)

# =====================================================
# 7. Paired statistics
# =====================================================

rng = np.random.default_rng(2026)
statistics = []

for key,g in pairs.groupby([
    "regularity","eta"
]):

    reg,eta = key

    for metric in metrics:

        col = metric+"_reduction"

        reductions = g[col].dropna()

        x = g[metric+"_base"]
        y = g[metric+"_prop"]

        seed_values = (
            g.groupby("seed")[col]
            .median()
            .dropna()
            .to_numpy()
        )

        bootstrap = np.median(
            rng.choice(
                seed_values,
                size=(10000,len(seed_values)),
                replace=True
            ),
            axis=1
        )

        pvalue = (
            wilcoxon(
                seed_values,
                alternative="two-sided"
            ).pvalue
            if np.any(seed_values != 0)
            else 1.0
        )

        statistics.append({
            "regularity": reg,
            "eta": eta,
            "metric": metric,
            "pairs": len(g),
            "seed_clusters": len(seed_values),
            "mean_reduction": reductions.mean(),
            "median_reduction": reductions.median(),
            "std_reduction": reductions.std(),
            "aggregate_reduction": (
                100*(1-y.sum()/x.sum())
                if x.sum()>0 else np.nan
            ),
            "wins": int((y<x).sum()),
            "ties": int((y==x).sum()),
            "losses": int((y>x).sum()),
            "seed_median_reduction": (
                np.median(seed_values)
            ),
            "bootstrap_low": (
                np.quantile(bootstrap,0.025)
            ),
            "bootstrap_high": (
                np.quantile(bootstrap,0.975)
            ),
            "wilcoxon_p": pvalue
        })

stats = pd.DataFrame(statistics)

# Holm correction over all tests

p = stats["wilcoxon_p"].to_numpy()
idx = np.argsort(p)

adjusted = np.maximum.accumulate(
    (len(p)-np.arange(len(p)))*p[idx]
)

holm = np.empty(len(p))
holm[idx] = np.minimum(adjusted,1.0)

stats["holm_p"] = holm

stats.to_csv(
    OUT/"paired_statistics.csv",
    index=False
)

# =====================================================
# 8. Convergence plots
# =====================================================

styles = {
    "classical": ("black","o","-"),
    "F50": ("tab:blue","s","--"),
    "FT50": ("tab:cyan","^","-."),
    "F90": ("tab:red","D","--"),
    "FT90": ("tab:green","v","-.")
}

for reg in REGULARITIES:

    fig,axes = plt.subplots(
        1,3,figsize=(12,3.8)
    )

    for ax,alpha in zip(axes,ALPHAS):

        subset = accuracy[
            (accuracy.regularity==reg)
            & (accuracy.alpha==alpha)
        ]

        for method in METHODS:

            g = subset[
                subset.method==method
            ].sort_values("h")

            color,marker,ls = styles[method]

            ax.loglog(
                g.h,
                g.E_total_mean,
                color=color,
                marker=marker,
                linestyle=ls,
                label=method,
                linewidth=1.4,
                markersize=5
            )

        g = subset[
            subset.method=="classical"
        ].sort_values("h")

        h = g.h.to_numpy()

        p = (
            1.0 if reg=="smooth"
            else alpha
        )

        reference = (
            0.7*g.E_total_mean.iloc[0]
            *(h/h[0])**p
        )

        ax.loglog(
            h,reference,
            "k:",
            label=f"Reference slope {p:g}"
        )

        ax.set_title(
            rf"$\alpha={alpha}$"
        )

        ax.set_xlabel("Time step h")

        ax.grid(
            True,which="both",alpha=0.2
        )

    axes[0].set_ylabel(
        "Maximum analytical error"
    )

    handles,labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,labels,
        loc="lower center",
        ncol=3,
        fontsize=8
    )

    fig.tight_layout(
        rect=[0,0.15,1,1]
    )

    fig.savefig(
        OUT/f"convergence_{reg}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

# =====================================================
# 9. Error decomposition plot
# =====================================================

fig,axes = plt.subplots(
    2,3,figsize=(12,7)
)

for i,reg in enumerate(REGULARITIES):

    for j,alpha in enumerate(ALPHAS):

        ax = axes[i,j]

        g = accuracy[
            (accuracy.regularity==reg)
            & (accuracy.alpha==alpha)
            & (accuracy.method=="FT90")
        ].sort_values("h")

        ax.loglog(
            g.h,g.E_disc,
            "ko-",label="Discretization"
        )

        ax.loglog(
            g.h,g.E_solver_mean,
            "bs--",label="VQLS solver (mean)"
        )

        ax.loglog(
            g.h,g.E_solver_max,
            "r^:",label="VQLS solver (max)"
        )

        ax.set_title(
            f"{reg}, alpha={alpha}"
        )

        ax.set_xlabel("Time step h")
        ax.grid(True,alpha=0.2)

        if j==0:
            ax.set_ylabel("Maximum error")

handles,labels = (
    axes[0,0].get_legend_handles_labels()
)

fig.legend(
    handles,labels,
    loc="lower center",
    ncol=3
)

fig.tight_layout(
    rect=[0,0.06,1,1]
)

fig.savefig(
    OUT/"error_decomposition.pdf",
    bbox_inches="tight"
)

plt.close(fig)

# =====================================================
# 10. Cost reduction plot
# =====================================================

fig,axes = plt.subplots(
    1,2,figsize=(10,4)
)

for ax,reg in zip(axes,REGULARITIES):

    values = []
    labels = []

    for eta in [0.5,0.9]:

        for alpha in ALPHAS:

            g = pairs[
                (pairs.regularity==reg)
                & (pairs.eta==eta)
                & (pairs.alpha==alpha)
            ]

            values.append(
                g[
                    "quantum_measurement_calls_reduction"
                ].to_numpy()
            )

            labels.append(
                f"{eta:g}\n{alpha:g}"
            )

    ax.boxplot(
        values,
        tick_labels=labels
    )

    ax.axhline(
        0,color="black",
        linewidth=0.8
    )

    ax.set_title(reg)
    ax.set_xlabel("eta / alpha")
    ax.grid(True,axis="y",alpha=0.2)

axes[0].set_ylabel(
    "Circuit evaluation reduction (%)"
)

fig.tight_layout()

fig.savefig(
    OUT/"cost_reduction.pdf",
    bbox_inches="tight"
)

plt.close(fig)

# =====================================================
# 11. Main report
# =====================================================

print("\n"+"="*75)
print("G13: FINAL ANALYSIS")
print("="*75)

print("\nCLASSICAL CONVERGENCE ORDERS")

print(
    orders[
        orders.method=="classical"
    ][[
        "regularity",
        "alpha",
        "h_coarse",
        "h_fine",
        "p_obs",
        "expected_order"
    ]].to_string(
        index=False,
        float_format=lambda x:f"{x:.6f}"
    )
)

print("\nFINEST-GRID CONVERGENCE ORDERS")

fine = order_summary[
    np.isclose(
        order_summary.h_fine,0.01
    )
]

print(
    fine[[
        "regularity",
        "alpha",
        "method",
        "p_mean",
        "p_min",
        "p_max",
        "expected_order"
    ]].to_string(
        index=False,
        float_format=lambda x:f"{x:.6f}"
    )
)

print("\nERROR DECOMPOSITION")

q = df[df.method!="classical"]

for key,g in q.groupby([
    "regularity","method"
]):

    print(
        key,
        f"max solver error={g.E_solver.max():.6e}",
        f"max ratio={g.error_ratio.max():.6e}",
        f"mean ratio={g.error_ratio.mean():.6e}"
    )

print(
    "\nWorst solver/discretization ratio:",
    q.error_ratio.max()
)

print(
    "\nWorst-case configuration:"
)

print(
    q.loc[
        q.error_ratio.idxmax(),
        [
            "regularity","alpha","h",
            "method","seed",
            "E_disc","E_solver",
            "E_total","error_ratio"
        ]
    ].to_string()
)

print("\nPAIRED COMPUTATIONAL STATISTICS")

print(
    stats[[
        "regularity",
        "eta",
        "metric",
        "pairs",
        "mean_reduction",
        "median_reduction",
        "aggregate_reduction",
        "wins",
        "ties",
        "losses",
        "wilcoxon_p",
        "holm_p"
    ]].to_string(
        index=False,
        float_format=lambda x:f"{x:.6f}"
    )
)

print("\nIMMEDIATE ACCEPTANCE")

for key,g in pairs.groupby([
    "regularity","eta"
]):

    print(
        key,
        f"random={100*g.immediate_base.mean():.4f}%",
        f"proposed={100*g.immediate_prop.mean():.4f}%"
    )

print("\nAll results saved to:",OUT)
print("G13 ANALYSIS COMPLETED")

