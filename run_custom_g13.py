#!/usr/bin/env python3

import argparse
import json
import time
import math
import numpy as np

from pathlib import Path

from run_custom_g10 import (
    QuantumVQLS,
    save_csv
)

# =====================================================
# 1. Manufactured fractional benchmark
# =====================================================

DIM = 3
Y0 = np.ones(DIM)
C = np.array([0.5, -0.3, 0.2])
I = np.eye(DIM)


def exact_solution(t, alpha, regularity):

    beta = 2.0 if regularity == "smooth" else alpha

    return Y0 + C * t**beta


def exact_caputo(t, alpha, regularity):

    beta = 2.0 if regularity == "smooth" else alpha

    coefficient = (
        math.gamma(beta + 1.0)
        / math.gamma(beta + 1.0 - alpha)
    )

    power = beta - alpha

    return C * coefficient * (
        1.0 if power == 0 else t**power
    )


def coupling_matrix(t):

    return np.array([
        [-2.0, 0.4*np.cos(t), 0.2],
        [0.3, -1.5, 0.4*np.sin(t)],
        [0.2*np.sin(t), 0.3, -1.0]
    ])


def rhs(t, y, alpha, regularity):

    e = y - exact_solution(
        t, alpha, regularity
    )

    q = 0.2 * np.array([
        e[1]*e[2],
        e[0]*e[2],
        e[0]*e[1]
    ])

    return (
        exact_caputo(t, alpha, regularity)
        + coupling_matrix(t) @ e
        + q
    )


def jac(t, y, alpha, regularity):

    e = y - exact_solution(
        t, alpha, regularity
    )

    Q = 0.2 * np.array([
        [0.0, e[2], e[1]],
        [e[2], 0.0, e[0]],
        [e[1], e[0], 0.0]
    ])

    return coupling_matrix(t) + Q


# =====================================================
# 2. Full-memory GL weights
# =====================================================

def gl_weights(N, alpha):

    w = np.ones(N+1)

    for j in range(1, N+1):

        w[j] = w[j-1] * (
            1.0 - (alpha+1.0)/j
        )

    return w


# =====================================================
# 3. Original VQLS solver
# =====================================================

def make_solver(args):

    if args.method == "classical":
        return None

    q = QuantumVQLS(
        dim=DIM,
        layers=args.layers,
        shots=None,
        noise=0.0,
        seed=args.seed,
        maxeval=args.budget,
        eta_mode=args.method,
        max_restarts=args.max_restarts,
        max_step_retries=args.max_step_retries
    )

    q.custom_lr = args.lr
    q.custom_budget = args.budget

    q.selective = False
    q.temporal_selective = False

    q.temporal = args.method in [
        "FT50", "FT90"
    ]

    q.temporal_memory = {}
    q.pending_memory = {}

    q.theta_prev = None
    q.b_prev = None
    q.J_prev = None

    q.warm_threshold = 0.9
    q.jac_threshold = 0.1

    return q


# =====================================================
# 4. GL nonlinear integration
# =====================================================

def integrate(args):

    N = int(round(args.T / args.h))
    h = args.T / N

    t = np.linspace(0, args.T, N+1)

    Y = np.zeros((N+1, DIM))
    Y[0] = Y0

    alpha = args.alpha
    ha = h**alpha

    w = gl_weights(N, alpha)

    q = make_solver(args)

    classical = args.method == "classical"

    eta = (
        0.5 if args.method in ["F50", "FT50"]
        else 0.9
    )

    logs = []
    residuals = [0.0]

    completed_steps = 0
    failure_reason = ""

    start = time.perf_counter()

    for n in range(1, N+1):

        tn = t[n]

        history = Y0 - np.einsum(
            "i,ij->j",
            w[1:n+1],
            Y[n-1::-1] - Y0,
            optimize=False
        )

        def fj(z):

            F = (
                z
                - ha*rhs(
                    tn, z, alpha,
                    args.regularity
                )
                - history
            )

            J = I - ha*jac(
                tn, z, alpha,
                args.regularity
            )

            return F, J

        step_success = False

        max_retries = (
            0 if classical
            else args.max_step_retries
        )

        for retry in range(max_retries+1):

            z = Y[n-1].copy()

            if q is not None:

                q.pending_memory = {}
                q.theta_prev = None
                q.b_prev = None
                q.J_prev = None

            retry_failed = False

            for k in range(args.newton_maxiter):

                F, J = fj(z)

                fn = float(
                    np.linalg.norm(F)
                )

                if fn <= args.newton_tol:
                    break

                if classical:

                    delta = np.linalg.solve(J, -F)

                    metrics = dict(
                        accepted=1,
                        rho=float(
                            np.linalg.norm(J@delta+F)/fn
                        ),
                        measurement_calls=0,
                        optimizer_steps=0,
                        restarts=0,
                        temporal_used=0
                    )

                else:

                    delta, metrics = q.solve(
                        J, -F, eta,
                        warm=False,
                        step=n,
                        newton_iter=k,
                        step_retry=retry
                    )

                row = dict(
                    step=n,
                    time=float(tn),
                    newton_iter=k,
                    step_retry=retry,
                    nonlinear_residual=fn,
                    eta=0.0 if classical else eta,
                    condition_number=float(
                        np.linalg.cond(J)
                    ),
                    **metrics
                )

                if delta is None:

                    row["failure_reason"] = (
                        "VQLS forcing condition failed"
                    )

                    logs.append(row)

                    retry_failed = True
                    failure_reason = row["failure_reason"]

                    break

                # Armijo line search

                ls = 1.0
                accepted_ls = False

                while ls >= 1.0/4096:

                    trial = z + ls*delta

                    fn_after = float(
                        np.linalg.norm(fj(trial)[0])
                    )

                    if fn_after <= (
                        1.0 - 1e-4*ls
                    )*fn:

                        accepted_ls = True
                        break

                    ls *= 0.5

                row["linesearch"] = ls

                row["nonlinear_residual_after"] = (
                    fn_after if accepted_ls else fn
                )

                row["line_search_accepted"] = int(
                    accepted_ls
                )

                logs.append(row)

                if not accepted_ls:

                    retry_failed = True
                    failure_reason = "Line search failed"

                    break

                z = trial

            final_residual = float(
                np.linalg.norm(fj(z)[0])
            )

            if (
                not retry_failed
                and final_residual <= args.newton_tol
            ):

                Y[n] = z

                residuals.append(final_residual)

                if q is not None and q.temporal:

                    q.temporal_memory = dict(
                        q.pending_memory
                    )

                step_success = True
                completed_steps = n

                break

            if not retry_failed:

                failure_reason = (
                    "Newton iteration limit reached"
                )

        if not step_success:

            print(
                f"FAILED at step {n}: "
                f"{failure_reason}",
                flush=True
            )

            break

        if n % 25 == 0:

            print(
                f"{args.regularity} "
                f"alpha={alpha} "
                f"h={h:g} "
                f"{args.method} "
                f"seed={args.seed}: "
                f"{n}/{N}",
                flush=True
            )

    elapsed = time.perf_counter() - start

    success = completed_steps == N

    t = t[:completed_steps+1]
    Y = Y[:completed_steps+1]

    Y_exact = np.array([
        exact_solution(
            tn, alpha, args.regularity
        )
        for tn in t
    ])

    errors = np.linalg.norm(
        Y-Y_exact, axis=1
    )

    # =================================================
    # 5. Output
    # =================================================

    folder = Path(args.out) / (
        f"{args.regularity}"
        f"_alpha{alpha:g}"
        f"_h{h:g}"
        f"_N{N}"
        f"_{args.method}"
        f"_seed{args.seed}"
    )

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    for row in logs:

        if isinstance(
            row.get("attempt_seeds"), list
        ):

            row["attempt_seeds"] = json.dumps(
                row["attempt_seeds"]
            )

    save_csv(
        folder/"newton_log.csv",
        logs
    )

    np.savez_compressed(
        folder/"trajectory.npz",
        time=t,
        states=Y,
        exact_states=Y_exact,
        errors=errors,
        nonlinear_residuals=np.array(residuals)
    )

    total_calls = sum(
        r.get("measurement_calls",0)
        for r in logs
    )

    total_updates = sum(
        r.get("optimizer_steps",0)
        for r in logs
    )

    immediate = sum(
        r.get("accepted",0)==1
        and r.get("optimizer_steps",-1)==0
        and r.get("restarts",-1)==0
        and r.get("measurement_calls",0)==3
        for r in logs
    )

    summary = dict(
        regularity=args.regularity,
        alpha=alpha,
        h=h,
        N=N,
        T=args.T,
        method=args.method,
        seed=args.seed,
        eta=0.0 if classical else eta,
        dim=DIM,
        qubits=2,
        success=int(success),
        steps_completed=completed_steps,
        steps_requested=N,
        newton_corrections=len(logs),
        quantum_measurement_calls=int(total_calls),
        optimizer_steps=int(total_updates),
        immediate_acceptances=int(immediate),
        failed_corrections=sum(
            not r.get("accepted",0)
            for r in logs
        ),
        vqls_restarts=sum(
            r.get("restarts",0)
            for r in logs
        ),
        fallbacks=0,
        max_error=float(errors.max()),
        final_error=float(errors[-1]),
        max_nonlinear_residual=float(
            max(residuals)
        ),
        runtime_seconds=elapsed,
        failure_reason=(
            "" if success else failure_reason
        )
    )

    (folder/"config.json").write_text(
        json.dumps(vars(args),indent=2)
    )

    (folder/"summary.json").write_text(
        json.dumps(summary,indent=2)
    )

    print(
        json.dumps(summary,indent=2),
        flush=True
    )

    return success


# =====================================================
# 6. Mathematical validation
# =====================================================

def validate_benchmark():

    rng = np.random.default_rng(2026)

    max_jac_error = 0.0
    max_rhs_error = 0.0

    eps = 1e-6

    for regularity in [
        "smooth", "singular"
    ]:

        for alpha in [0.7,0.8,0.9]:

            for t in [0.01,0.1,0.5,1.0,2.0]:

                ye = exact_solution(
                    t,alpha,regularity
                )

                error = np.linalg.norm(
                    rhs(t,ye,alpha,regularity)
                    - exact_caputo(
                        t,alpha,regularity
                    )
                )

                max_rhs_error = max(
                    max_rhs_error,error
                )

                y = ye + rng.normal(
                    0,0.2,size=DIM
                )

                J = jac(
                    t,y,alpha,regularity
                )

                Jfd = np.column_stack([
                    (
                        rhs(
                            t,y+eps*I[:,j],
                            alpha,regularity
                        )
                        - rhs(
                            t,y-eps*I[:,j],
                            alpha,regularity
                        )
                    )/(2*eps)
                    for j in range(DIM)
                ])

                error = np.linalg.norm(
                    J-Jfd,ord=np.inf
                )

                max_jac_error = max(
                    max_jac_error,error
                )

    print(
        "Manufactured RHS error:",
        max_rhs_error
    )

    print(
        "Finite-difference Jacobian error:",
        max_jac_error
    )

    assert max_rhs_error < 1e-12
    assert max_jac_error < 1e-7

    print("BENCHMARK VALIDATION PASSED")


# =====================================================
# 7. CLI
# =====================================================

def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--regularity",
        choices=["smooth","singular"],
        default="smooth"
    )

    p.add_argument(
        "--alpha",type=float,default=0.8
    )

    p.add_argument(
        "--h",type=float,default=0.02
    )

    p.add_argument(
        "--T",type=float,default=2.0
    )

    p.add_argument(
        "--method",
        choices=[
            "classical",
            "F50","FT50",
            "F90","FT90"
        ],
        default="FT90"
    )

    p.add_argument(
        "--seed",type=int,default=11
    )

    p.add_argument(
        "--layers",type=int,default=3
    )

    p.add_argument(
        "--lr",type=float,default=0.03
    )

    p.add_argument(
        "--budget",type=int,default=10000
    )

    p.add_argument(
        "--max-restarts",
        type=int,default=20
    )

    p.add_argument(
        "--max-step-retries",
        type=int,default=3
    )

    p.add_argument(
        "--newton-tol",
        type=float,default=1e-10
    )

    p.add_argument(
        "--newton-maxiter",
        type=int,default=100
    )

    p.add_argument(
        "--out",default="results_g13"
    )

    p.add_argument(
        "--validate-only",
        action="store_true"
    )

    args = p.parse_args()

    if args.validate_only:

        validate_benchmark()
        return

    assert 0 < args.alpha < 1
    assert args.h > 0
    assert args.T >= args.h

    success = integrate(args)

    if not success:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

