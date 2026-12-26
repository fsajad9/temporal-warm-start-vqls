#!/usr/bin/env python3

import json
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import wilcoxon, spearmanr

ROOT = Path("results_g12")
OUT = Path("results_g12_analysis")
OUT.mkdir(exist_ok=True)

METHODS = [
    "random",
    "within",
    "sequential",
    "matched"
]

BASELINES = METHODS[:-1]

KEYS = [
    "model", "scheme", "eta", "seed",
    "step", "newton_iter"
]

CONFIG = ["model", "scheme", "eta"]

# =====================================================
# 1. Load data
# =====================================================

files = sorted(ROOT.rglob("comparison.csv"))

assert len(files) == 30, (
    f"Expected 30 datasets, found {len(files)}"
)

df = pd.concat(
    [pd.read_csv(f) for f in files],
    ignore_index=True
)

history = pd.concat(
    [pd.read_csv(f.parent/"history_log.csv")
     for f in files],
    ignore_index=True
)

assert len(df) == 48160
assert len(history) == 12040

assert not df.duplicated(
    KEYS+["method"]
).any()

assert (df.groupby(KEYS).size()==4).all()

df.to_csv(
    OUT/"all_comparisons.csv",index=False
)

print("Loaded comparisons:",len(df))
print("History solves:",len(history))

# =====================================================
# 2. Full validation
# =====================================================

fields = [
    "initial_cost",
    "initial_residual",
    "initial_fidelity",
    "rho",
    "cost",
    "measurement_calls",
    "optimizer_steps",
    "accepted",
    "restarts"
]

wide = df.pivot(
    index=KEYS,
    columns="method"
)

def equal_rows(a,b,mask):

    errors = np.zeros(
        int(mask.sum()),dtype=bool
    )

    for field in fields:

        x = wide.loc[mask,(field,a)]
        y = wide.loc[mask,(field,b)]

        errors |= ~np.isclose(
            x,y,
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True
        )

    return int(errors.sum())


fallback_checks = 0
fallback_errors = 0

for method in METHODS[1:]:

    mask = (
        wide["source_available"][method]==0
    )

    fallback_checks += int(mask.sum())

    fallback_errors += equal_rows(
        method,"random",mask
    )

mask = (
    (wide["source_available"]["within"]==1)
    & (wide["source_available"]["sequential"]==1)
    & (
        wide["source_step"]["within"]
        == wide["source_step"]["sequential"]
    )
    & (
        wide["source_iter"]["within"]
        == wide["source_iter"]["sequential"]
    )
)

same_source_checks = int(mask.sum())

same_source_errors = equal_rows(
    "within","sequential",mask
)

acceptance_errors = int((
    (df.accepted==1)
    & (df.rho>df.eta+1e-12)
).sum())

budget_errors = int((
    df.measurement_calls
    > 10000*(df.restarts+1)
).sum())

immediate_errors = int((
    (df.immediate_acceptance==1)
    & (df.measurement_calls!=3)
).sum())

precheck_errors = int((
    (df.initial_residual<=df.eta)
    != (df.immediate_acceptance==1)
).sum())

validation = dict(
    target_instances=len(wide),
    comparisons=len(df),
    failed_solves=int((df.accepted==0).sum()),
    failed_history=int((history.accepted==0).sum()),
    fallback_checks=fallback_checks,
    fallback_errors=fallback_errors,
    same_source_checks=same_source_checks,
    same_source_errors=same_source_errors,
    acceptance_errors=acceptance_errors,
    budget_errors=budget_errors,
    immediate_errors=immediate_errors,
    precheck_errors=precheck_errors
)

(OUT/"validation.json").write_text(
    json.dumps(validation,indent=2)
)

print("\nVALIDATION")
print(json.dumps(validation,indent=2))

assert sum([
    fallback_errors,
    same_source_errors,
    acceptance_errors,
    budget_errors,
    immediate_errors,
    precheck_errors
])==0

# =====================================================
# 3. Overall and common-eligible summaries
# =====================================================

common = (
    (wide["source_available"]["within"]==1)
    & (wide["source_available"]["sequential"]==1)
    & (wide["source_available"]["matched"]==1)
)

eligible_keys = wide.index[common].to_frame(
    index=False
)

common_df = df.merge(
    eligible_keys,on=KEYS,how="inner"
)

def summarize(data,scope):

    rows = []

    for key,g in data.groupby(
        CONFIG+["method"]
    ):

        row = dict(zip(CONFIG+["method"],key))

        row.update(
            scope=scope,
            samples=len(g),
            seeds=g.seed.nunique(),
            source_pct=100*g.source_available.mean(),
            success_pct=100*g.accepted.mean(),
            immediate_pct=100*g.immediate_acceptance.mean(),
            total_calls=g.measurement_calls.sum(),
            total_updates=g.optimizer_steps.sum()
        )

        for col in [
            "initial_residual",
            "initial_fidelity",
            "initial_cost",
            "measurement_calls",
            "optimizer_steps",
            "runtime_seconds",
            "rho"
        ]:

            x = g[col]

            row.update({
                col+"_mean":x.mean(),
                col+"_median":x.median(),
                col+"_std":x.std(),
                col+"_q25":x.quantile(.25),
                col+"_q75":x.quantile(.75),
                col+"_max":x.max()
            })

        rows.append(row)

    return pd.DataFrame(rows)


summary = pd.concat([
    summarize(df,"overall"),
    summarize(common_df,"common_eligible")
],ignore_index=True)

summary.to_csv(
    OUT/"method_summary.csv",index=False
)

# =====================================================
# 4. Paired comparisons
# =====================================================

paired = []

for baseline in BASELINES:

    for scope in ["overall","pairwise_eligible"]:

        mask = np.ones(len(wide),dtype=bool)

        if scope=="pairwise_eligible":

            mask &= (
                wide["source_available"]["matched"]==1
            ).to_numpy()

            if baseline!="random":

                mask &= (
                    wide["source_available"][baseline]==1
                ).to_numpy()

        w = wide.loc[mask]

        p = w.index.to_frame(index=False)

        p["baseline"] = baseline
        p["scope"] = scope

        for col in [
            "measurement_calls",
            "optimizer_steps",
            "initial_residual",
            "initial_fidelity",
            "initial_cost",
            "immediate_acceptance",
            "runtime_seconds",
            "rho"
        ]:

            p[col+"_baseline"] = (
                w[col][baseline].to_numpy()
            )

            p[col+"_matched"] = (
                w[col]["matched"].to_numpy()
            )

        p["call_reduction_pct"] = 100*(
            1-p.measurement_calls_matched
            /p.measurement_calls_baseline
        )

        paired.append(p)

pairs = pd.concat(paired,ignore_index=True)

pairs.to_csv(
    OUT/"paired_comparisons.csv",index=False
)

# =====================================================
# 5. Aggregate paired summaries
# =====================================================

rows = []

for key,g in pairs.groupby(
    CONFIG+["baseline","scope"]
):

    a = g.measurement_calls_baseline
    b = g.measurement_calls_matched

    wins = int((b<a).sum())
    ties = int((b==a).sum())
    losses = int((b>a).sum())

    row = dict(zip(
        CONFIG+["baseline","scope"],key
    ))

    row.update(
        pairs=len(g),
        wins=wins,
        ties=ties,
        losses=losses,
        win_pct=100*wins/len(g),
        aggregate_reduction_pct=100*(1-b.sum()/a.sum()),
        median_pair_reduction_pct=g.call_reduction_pct.median(),
        mean_pair_reduction_pct=g.call_reduction_pct.mean(),
        immediate_gain_pp=100*(
            g.immediate_acceptance_matched.mean()
            -g.immediate_acceptance_baseline.mean()
        ),
        mean_fidelity_gain=(
            g.initial_fidelity_matched
            -g.initial_fidelity_baseline
        ).mean(),
        mean_residual_reduction=(
            g.initial_residual_baseline
            -g.initial_residual_matched
        ).mean()
    )

    rows.append(row)

paired_summary = pd.DataFrame(rows)

paired_summary.to_csv(
    OUT/"paired_summary.csv",index=False
)

# =====================================================
# 6. Seed-level statistical analysis
# =====================================================

seed_rows = []

for key,g in pairs.groupby(
    CONFIG+["baseline","scope","seed"]
):

    a = g.measurement_calls_baseline.sum()
    b = g.measurement_calls_matched.sum()

    row = dict(zip(
        CONFIG+["baseline","scope","seed"],key
    ))

    row.update(
        pairs=len(g),
        baseline_calls=a,
        matched_calls=b,
        reduction_pct=100*(1-b/a)
    )

    seed_rows.append(row)

seed_df = pd.DataFrame(seed_rows)

seed_df.to_csv(
    OUT/"seed_level_results.csv",index=False
)

rng = np.random.default_rng(2026)

stats = []

for key,g in seed_df.groupby(
    CONFIG+["baseline","scope"]
):

    a = g.baseline_calls.to_numpy()
    b = g.matched_calls.to_numpy()

    n = len(g)

    idx = rng.integers(
        0,n,size=(10000,n)
    )

    bootstrap = 100*(
        1-b[idx].sum(axis=1)
        /a[idx].sum(axis=1)
    )

    differences = a-b

    if np.all(differences==0):

        pvalue = 1.0

    else:

        pvalue = wilcoxon(
            differences,
            alternative="two-sided",
            method="auto"
        ).pvalue

    row = dict(zip(
        CONFIG+["baseline","scope"],key
    ))

    row.update(
        seeds=n,
        aggregate_reduction_pct=100*(1-b.sum()/a.sum()),
        mean_seed_reduction_pct=g.reduction_pct.mean(),
        std_seed_reduction_pct=g.reduction_pct.std(),
        median_seed_reduction_pct=g.reduction_pct.median(),
        min_seed_reduction_pct=g.reduction_pct.min(),
        max_seed_reduction_pct=g.reduction_pct.max(),
        bootstrap_low=np.quantile(bootstrap,.025),
        bootstrap_high=np.quantile(bootstrap,.975),
        seed_wins=int((b<a).sum()),
        seed_ties=int((b==a).sum()),
        seed_losses=int((b>a).sum()),
        wilcoxon_p=pvalue
    )

    stats.append(row)

stats = pd.DataFrame(stats)

# Holm correction across all reported tests.

p = stats.wilcoxon_p.to_numpy()
order = np.argsort(p)

adjusted = np.maximum.accumulate(
    (len(p)-np.arange(len(p)))*p[order]
)

holm = np.empty_like(p)
holm[order] = np.minimum(adjusted,1.)

stats["holm_p"] = holm

stats.to_csv(
    OUT/"statistical_tests.csv",index=False
)

# =====================================================
# 7. Mechanism: first versus later Newton iterations
# =====================================================

df["iteration_group"] = np.where(
    df.newton_iter==0,
    "first",
    "later"
)

mechanism = df.groupby(
    CONFIG+["method","iteration_group"]
).agg(
    samples=("accepted","size"),
    source_pct=("source_available","mean"),
    initial_residual=("initial_residual","mean"),
    initial_fidelity=("initial_fidelity","mean"),
    immediate_pct=("immediate_acceptance","mean"),
    mean_calls=("measurement_calls","mean"),
    mean_updates=("optimizer_steps","mean")
).reset_index()

mechanism["source_pct"] *= 100
mechanism["immediate_pct"] *= 100

mechanism.to_csv(
    OUT/"iteration_mechanism.csv",index=False
)

# =====================================================
# 8. Similarity and optimization effort
# =====================================================

corr_rows = []

available = df[df.source_available==1]

for key,g in available.groupby(
    CONFIG+["method","seed"]
):

    for x in [
        "source_rhs_similarity",
        "source_exact_direction_similarity",
        "source_jac_change",
        "initial_fidelity",
        "initial_residual"
    ]:

        for y in [
            "initial_residual",
            "measurement_calls",
            "optimizer_steps"
        ]:

            if x==y:
                continue

            valid = g[[x,y]].dropna()

            if (
                len(valid)<3
                or valid[x].nunique()<2
                or valid[y].nunique()<2
            ):

                correlation = np.nan

            else:

                correlation = spearmanr(
                    valid[x],valid[y]
                ).statistic

            row = dict(zip(
                CONFIG+["method","seed"],key
            ))

            row.update(
                x=x,
                y=y,
                samples=len(valid),
                spearman_r=correlation
            )

            corr_rows.append(row)

corr = pd.DataFrame(corr_rows)

corr.to_csv(
    OUT/"correlations_by_seed.csv",index=False
)

corr_summary = corr.groupby(
    CONFIG+["method","x","y"]
).spearman_r.agg(
    ["count","mean","median","min","max"]
).reset_index()

corr_summary.to_csv(
    OUT/"correlation_summary.csv",index=False
)

# =====================================================
# 9. Print main results
# =====================================================

pd.set_option("display.width",220)
pd.set_option("display.max_rows",100)

print("\n"+"="*100)
print("G12 OVERALL RESULTS")
print("="*100)

cols = CONFIG+[
    "method",
    "samples",
    "initial_residual_mean",
    "initial_fidelity_mean",
    "immediate_pct",
    "measurement_calls_mean",
    "optimizer_steps_mean"
]

print(
    summary[summary.scope=="overall"][cols]
    .round(5).to_string(index=False)
)

print("\n"+"="*100)
print("MATCHED VERSUS BASELINES: ELIGIBLE TARGETS")
print("="*100)

cols = CONFIG+[
    "baseline",
    "pairs",
    "wins",
    "ties",
    "losses",
    "aggregate_reduction_pct",
    "immediate_gain_pp"
]

print(
    paired_summary[
        paired_summary.scope=="pairwise_eligible"
    ][cols].round(4).to_string(index=False)
)

print("\n"+"="*100)
print("SEED-LEVEL STATISTICS: ELIGIBLE TARGETS")
print("="*100)

cols = CONFIG+[
    "baseline",
    "aggregate_reduction_pct",
    "bootstrap_low",
    "bootstrap_high",
    "seed_wins",
    "wilcoxon_p",
    "holm_p"
]

print(
    stats[stats.scope=="pairwise_eligible"][cols]
    .round(5).to_string(index=False)
)

print("\n"+"="*100)
print("FIRST VERSUS LATER NEWTON ITERATIONS")
print("="*100)

print(
    mechanism[
        mechanism.method.isin(
            ["sequential","matched"]
        )
    ].round(5).to_string(index=False)
)

print("\nOutput files:")

for f in sorted(OUT.iterdir()):
    print(f)

