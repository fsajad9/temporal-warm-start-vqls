#!/usr/bin/env python3

import argparse
import json
import time
from pathlib import Path

import numpy as np

from run_custom_g10 import (
    QuantumVQLS,
    rhs,
    jac,
    initial,
    gl_weight,
    save_csv
)

METHODS = [
    "random",
    "within",
    "sequential",
    "matched"
]


def build_systems(model, scheme, h, N, alpha, tol=1e-9):

    d = len(initial(model))
    I = np.eye(d)

    Y = np.zeros((N+1, d))
    Y[0] = initial(model)

    systems = []
    w = gl_weight(N, alpha)

    for n in range(1, N+1):

        yp = Y[n-1].copy()

        if scheme == "GL":

            history = Y[0] - sum(
                w[j]*(Y[n-j]-Y[0])
                for j in range(1, n+1)
            )

            def fj(z):
                return (
                    z-h**alpha*rhs(model,z)-history,
                    I-h**alpha*jac(model,z)
                )

        elif scheme == "BDF2" and n >= 2:

            ym = Y[n-2].copy()

            def fj(z):
                return (
                    3*z-4*yp+ym-2*h*rhs(model,z),
                    3*I-2*h*jac(model,z)
                )

        else:

            def fj(z):
                return (
                    z-yp-h*rhs(model,z),
                    I-h*jac(model,z)
                )

        z = yp.copy()

        for k in range(51):

            F, J = fj(z)
            fn = float(np.linalg.norm(F))

            if fn <= tol:
                break

            if k == 50:
                raise RuntimeError(
                    f"Reference Newton failed: n={n}"
                )

            b = -F

            # Used ONLY to construct the common reference path.
            delta = np.linalg.solve(J,b)

            systems.append(dict(
                step=n,
                newton_iter=k,
                time=n*h,
                J=J.copy(),
                b=b.copy(),
                nonlinear_residual=fn,
                exact_direction=delta/np.linalg.norm(delta)
            ))

            ls = 1.0

            while ls >= 1/4096:

                trial = z+ls*delta

                if np.linalg.norm(fj(trial)[0]) <= (
                    1-1e-4*ls
                )*fn:
                    break

                ls *= 0.5

            if ls < 1/4096:
                raise RuntimeError(
                    "Reference line search failed"
                )

            z = trial

        Y[n] = z

    return systems, Y


def make_solver(d, args):

    q = QuantumVQLS(
        dim=d,
        layers=args.layers,
        shots=None,
        noise=args.noise,
        seed=args.seed,
        maxeval=500,
        eta_mode="fixed",
        max_restarts=args.max_restarts,
        max_step_retries=0
    )

    q.custom_lr = args.lr
    q.custom_budget = args.budget

    q.selective = False
    q.temporal = False

    q.theta_prev = None
    q.b_prev = None
    q.J_prev = None

    return q


def random_theta(q, n, k):

    seed = q.base_seed+10007*n+101*k

    return np.random.default_rng(seed).uniform(
        -np.pi,
        np.pi,
        (q.layers,q.n,3)
    )


def initial_diagnostics(q, J, b, theta, exact):

    d = len(b)
    D = q.D

    Jp = np.eye(D)
    Jp[:d,:d] = J

    bp = np.zeros(D)
    bp[:d] = b

    bn = np.linalg.norm(bp)

    A = Jp/np.linalg.norm(Jp,2)
    bh = bp/bn

    H = A.T @ (
        np.eye(D)-np.outer(bh,bh)
    ) @ A

    G = A.T @ A

    numerator = float(q.measure(theta,H))
    denominator = float(q.measure(theta,G))

    cost = max(
        0.,
        numerator/max(denominator,1e-12)
    )

    u, read_calls, purity = q.direction(theta)

    Ju = Jp@u
    den = float(Ju@Ju)

    scale = float(Ju@bp)/den if den>1e-24 else 0.

    delta = scale*u[:d]

    rho = np.linalg.norm(J@delta-b)/bn

    target = np.zeros(D)
    target[:d] = exact

    fidelity = float(
        np.clip(abs(target@u)**2,0.,1.)
    )

    return dict(
        initial_cost=float(cost),
        initial_residual=float(rho),
        initial_fidelity=fidelity,
        initial_purity_proxy=float(purity),
        diagnostic_calls=2+read_calls
    )


def source_similarity(target, source):

    if source is None:
        return dict(
            rhs_similarity=np.nan,
            exact_direction_similarity=np.nan,
            jac_change=np.nan
        )

    b1 = target["b"]
    b0 = source["b"]

    u1 = target["exact_direction"]
    u0 = source["exact_direction"]

    J1 = target["J"]
    J0 = source["J"]

    return dict(
        rhs_similarity=float(
            abs(b1@b0)/
            (np.linalg.norm(b1)*np.linalg.norm(b0))
        ),
        exact_direction_similarity=float(
            abs(u1@u0)**2
        ),
        jac_change=float(
            np.linalg.norm(J1-J0,"fro")/
            np.linalg.norm(J0,"fro")
        )
    )


def generate_history(systems, args):

    q = make_solver(len(systems[0]["b"]),args)

    history = {}
    history_logs = []

    for i, s in enumerate(systems):

        n = s["step"]
        k = s["newton_iter"]

        q.theta_prev = None
        q.b_prev = None
        q.J_prev = None

        start = time.perf_counter()

        delta, metrics = q.solve(
            s["J"],
            s["b"],
            args.eta,
            False,
            step=n,
            newton_iter=k,
            step_retry=0
        )

        elapsed = time.perf_counter()-start

        history_logs.append(dict(
            step=n,
            newton_iter=k,
            runtime_seconds=elapsed,
            **metrics
        ))

        if delta is not None:

            history[(n,k)] = dict(
                theta=q.theta_prev.copy(),
                system=s
            )

        if (i+1)%20 == 0 or i+1 == len(systems):

            print(
                f"History: {i+1}/{len(systems)}",
                flush=True
            )

    return history, history_logs


def compare(systems, history, args):

    q = make_solver(len(systems[0]["b"]),args)

    rows = []
    previous = None

    for i,s in enumerate(systems):

        n = s["step"]
        k = s["newton_iter"]

        J = s["J"]
        b = s["b"]

        sources = {
            "random":None,
            "within":history.get((n,k-1)),
            "sequential":previous,
            "matched":history.get((n-1,k))
        }

        fresh = random_theta(q,n,k)

        for method in METHODS:

            source = sources[method]

            available = source is not None

            theta = (
                source["theta"].copy()
                if available else fresh.copy()
            )

            diagnostics = initial_diagnostics(
                q,J,b,theta,s["exact_direction"]
            )

            similarity = source_similarity(
                s,
                source["system"] if available else None
            )

            q.theta_prev = (
                theta.copy() if available else None
            )

            q.b_prev = None
            q.J_prev = None

            start = time.perf_counter()

            delta, metrics = q.solve(
                J,
                b,
                args.eta,
                available,
                step=n,
                newton_iter=k,
                step_retry=0
            )

            elapsed = time.perf_counter()-start

            row = dict(
                model=args.model,
                scheme=args.scheme,
                alpha=args.alpha,
                eta=args.eta,
                seed=args.seed,
                noise=args.noise,
                step=n,
                newton_iter=k,
                time=s["time"],
                method=method,
                source_available=int(available),
                random_initialization=int(not available),
                source_step=(
                    source["system"]["step"]
                    if available else -1
                ),
                source_iter=(
                    source["system"]["newton_iter"]
                    if available else -1
                ),
                nonlinear_residual=s["nonlinear_residual"],
                condition_number=float(np.linalg.cond(J)),
                immediate_acceptance=int(
                    metrics["accepted"] == 1
                    and metrics["optimizer_steps"] == 0
                    and metrics["restarts"] == 0
                ),
                runtime_seconds=elapsed,
                **diagnostics,
                **metrics
            )

            row.update({
                "source_"+key:value
                for key,value in similarity.items()
            })

            rows.append(row)

        # Update shared history only AFTER all methods
        # have been tested on the current target.
        record = history.get((n,k))

        if record is not None:
            previous = record

        if (i+1)%20 == 0 or i+1 == len(systems):

            print(
                f"Comparison: {i+1}/{len(systems)}",
                flush=True
            )

    return rows


def report(rows):

    print("\nG12 CONTROLLED COMPARISON")
    print("="*105)

    print(
        f"{'Method':12s} {'Runs':>6s} "
        f"{'Source%':>9s} {'Init rho':>12s} "
        f"{'Fidelity':>12s} {'Immediate%':>12s} "
        f"{'Mean calls':>12s} {'Success%':>10s}"
    )

    for method in METHODS:

        g = [r for r in rows if r["method"]==method]

        def mean(key):
            return np.mean([r[key] for r in g])

        print(
            f"{method:12s} {len(g):6d} "
            f"{100*mean('source_available'):9.2f} "
            f"{mean('initial_residual'):12.4e} "
            f"{mean('initial_fidelity'):12.4e} "
            f"{100*mean('immediate_acceptance'):12.2f} "
            f"{mean('measurement_calls'):12.2f} "
            f"{100*mean('accepted'):10.2f}"
        )

    # Matched versus sequential when both sources exist.
    groups = {}

    for r in rows:
        key = (r["step"],r["newton_iter"])
        groups.setdefault(key,{})[r["method"]] = r

    paired = []

    for g in groups.values():

        a = g["sequential"]
        b = g["matched"]

        if not (
            a["source_available"]
            and b["source_available"]
        ):
            continue

        paired.append((
            a["measurement_calls"],
            b["measurement_calls"]
        ))

    print("\nMatched versus sequential:")
    print("Common eligible targets:",len(paired))

    if paired:

        a,b = np.asarray(paired).T

        print("Matched wins:",int(np.sum(b<a)))
        print("Ties:",int(np.sum(b==a)))
        print("Sequential wins:",int(np.sum(b>a)))

        if a.sum()>0:
            print(
                "Aggregate call reduction (%):",
                100*(1-b.sum()/a.sum())
            )


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--model",
        choices=["stiff","financial"],
        default="financial"
    )

    p.add_argument(
        "--scheme",
        choices=["BDF2","GL"],
        default="BDF2"
    )

    p.add_argument("--h",type=float,default=.02)
    p.add_argument("--N",type=int,default=20)
    p.add_argument("--alpha",type=float,default=.8)
    p.add_argument("--eta",type=float,default=.9)
    p.add_argument("--seed",type=int,default=11)
    p.add_argument("--noise",type=float,default=0.)
    p.add_argument("--layers",type=int,default=3)
    p.add_argument("--lr",type=float,default=.03)
    p.add_argument("--budget",type=int,default=10000)
    p.add_argument("--max-restarts",type=int,default=20)
    p.add_argument("--out",default="results_g12")

    args = p.parse_args()

    if not 0 < args.eta < 1:
        p.error("Require 0 < eta < 1")

    out = Path(args.out)/(
        f"{args.model}_{args.scheme}"
        f"_alpha{args.alpha:g}"
        f"_h{args.h:g}_N{args.N}"
        f"_eta{args.eta:g}"
        f"_p{args.noise:g}"
        f"_seed{args.seed}"
    )

    out.mkdir(parents=True,exist_ok=True)

    (out/"config.json").write_text(
        json.dumps(vars(args),indent=2)
    )

    systems,Y = build_systems(
        args.model,args.scheme,
        args.h,args.N,args.alpha
    )

    print("Reference systems:",len(systems))

    if not systems:
        raise RuntimeError("No reference systems")

    np.savez_compressed(
        out/"reference_systems.npz",
        states=Y,
        J=np.stack([s["J"] for s in systems]),
        b=np.stack([s["b"] for s in systems]),
        exact_direction=np.stack([
            s["exact_direction"] for s in systems
        ]),
        step=np.array([s["step"] for s in systems]),
        newton_iter=np.array([
            s["newton_iter"] for s in systems
        ])
    )

    print("\nPHASE A: COMMON HISTORY",flush=True)

    history,history_logs = generate_history(
        systems,args
    )

    save_csv(out/"history_log.csv",history_logs)

    np.savez_compressed(
        out/"history_parameters.npz",
        step=np.array([key[0] for key in history]),
        newton_iter=np.array([key[1] for key in history]),
        theta=np.array([
            r["theta"] for r in history.values()
        ])
    )

    print(
        f"History accepted: {len(history)}/{len(systems)}"
    )

    print("\nPHASE B: CONTROLLED COMPARISON",flush=True)

    rows = compare(systems,history,args)

    save_csv(out/"comparison.csv",rows)

    report(rows)

    print("\nResults:",out)


if __name__=="__main__":
    main()
