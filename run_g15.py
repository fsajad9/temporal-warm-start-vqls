import argparse
import json
import csv
import time
import numpy as np

from pathlib import Path
from scipy.sparse import diags, eye
from scipy.sparse.linalg import (
    gmres,
    spsolve,
    LinearOperator
)


# =====================================================
# 1. Fisher-KPP model: identical to G9
# =====================================================

class FisherKPP:

    def __init__(self,dim):

        self.dim = dim

        self.dx = 1.0/(dim+1)

        self.a = 0.01/self.dx**2

        self.L = diags(
            [
                np.full(dim-1,self.a),
                np.full(dim,-2*self.a),
                np.full(dim-1,self.a)
            ],
            [-1,0,1],
            shape=(dim,dim),
            format="csr"
        )

        self.I = eye(
            dim,
            format="csr"
        )

    def initial(self):

        x = np.arange(
            1,self.dim+1
        )/(self.dim+1)

        return (
            0.5*np.sin(np.pi*x)
            +0.1*np.sin(2*np.pi*x)
        )

    def rhs(self,y):

        return self.L@y+y*(1-y)

    def jac(self,y):

        return (
            self.L
            +diags(
                1-2*y,
                format="csr"
            )
        )


# =====================================================
# 2. Sparse BDF residual and Jacobian
# =====================================================

def make_system(model,n,h,yp,ym):

    if n == 1:

        def residual(z):

            return (
                z-yp-h*model.rhs(z)
            )

        def jacobian(z):

            return (
                model.I-h*model.jac(z)
            ).tocsr()

    else:

        def residual(z):

            return (
                3*z-4*yp+ym
                -2*h*model.rhs(z)
            )

        def jacobian(z):

            return (
                3*model.I
                -2*h*model.jac(z)
            ).tocsr()

    return residual,jacobian


# =====================================================
# 3. Linear solver
# =====================================================

def solve_linear(
    J,b,eta,method,source,
    restart,max_cycles
):

    start = time.perf_counter()

    bn = np.linalg.norm(b)

    if not np.isfinite(bn) or bn <= 0:

        raise ValueError(
            "Invalid right-hand side"
        )

    metrics = {
        "accepted":0,
        "rho":None,
        "initial_rho":None,
        "gmres_iterations":0,
        "gmres_matvecs":0,
        "scaling_matvecs":0,
        "verification_matvecs":0,
        "total_matvecs":0,
        "immediate_acceptance":0,
        "source_available":int(
            source is not None
        ),
        "warm_used":0,
        "gmres_info":0,
        "linear_runtime_seconds":0.0,
        "fallbacks":0
    }

    def finish(delta):

        metrics["total_matvecs"] = (
            metrics["gmres_matvecs"]
            +metrics["scaling_matvecs"]
            +metrics["verification_matvecs"]
        )

        metrics["linear_runtime_seconds"] = (
            time.perf_counter()-start
        )

        return delta,metrics

    # Independent direct Newton reference.

    if method == "direct":

        delta = spsolve(
            J.tocsc(),b
        )

        rho = float(
            np.linalg.norm(
                J@delta-b
            )/bn
        )

        metrics["verification_matvecs"] += 1

        metrics["rho"] = rho

        metrics["accepted"] = int(
            np.all(np.isfinite(delta))
            and rho <= 1e-8
        )

        return finish(
            delta if metrics["accepted"]
            else None
        )

    # ================================================
    # GMRES initialization
    # ================================================

    x0 = np.zeros_like(b)

    rho0 = 1.0

    if source is not None:

        un = np.linalg.norm(source)

        if np.isfinite(un) and un > 1e-30:

            u = source/un

            v = J@u

            metrics["scaling_matvecs"] += 1

            vv = float(v@v)

            if vv > 1e-30:

                scale = float(v@b)/vv

                x0 = scale*u

                # Reuse J@u to avoid a redundant
                # matrix-vector product.

                rho0 = float(
                    np.linalg.norm(
                        scale*v-b
                    )/bn
                )

                metrics["warm_used"] = 1

    metrics["initial_rho"] = rho0

    # Residual-first acceptance, as in G14.

    if rho0 <= eta:

        rho = float(
            np.linalg.norm(
                J@x0-b
            )/bn
        )

        metrics["verification_matvecs"] += 1

        if rho <= eta:

            metrics["rho"] = rho

            metrics["accepted"] = 1

            metrics["immediate_acceptance"] = 1

            return finish(x0)

    # ================================================
    # Count actual GMRES matrix-vector products
    # ================================================

    def matvec(v):

        metrics["gmres_matvecs"] += 1

        return J@v

    A = LinearOperator(
        shape=J.shape,
        matvec=matvec,
        dtype=np.float64
    )

    def callback(pr_norm):

        metrics["gmres_iterations"] += 1

    delta,info = gmres(
        A,
        b,
        x0=x0,
        rtol=eta,
        atol=0.0,
        restart=min(
            restart,len(b)
        ),
        maxiter=max_cycles,
        callback=callback,
        callback_type="pr_norm"
    )

    rho = float(
        np.linalg.norm(
            J@delta-b
        )/bn
    )

    metrics["verification_matvecs"] += 1

    metrics["rho"] = rho

    metrics["gmres_info"] = int(info)

    metrics["accepted"] = int(
        np.all(np.isfinite(delta))
        and np.isfinite(rho)
        and rho <= eta+1e-12
    )

    # No direct-solver fallback.

    return finish(
        delta if metrics["accepted"]
        else None
    )


# =====================================================
# 4. Time integration
# =====================================================

def integrate(args):

    start = time.perf_counter()

    model = FisherKPP(args.dim)

    N = int(round(args.T/args.h))

    h = args.T/N

    times = np.linspace(
        0,args.T,N+1
    )

    Y = np.full(
        (N+1,args.dim),
        np.nan
    )

    Y[0] = model.initial()

    residuals = np.full(
        N+1,np.nan
    )

    residuals[0] = 0.0

    tag = (
        f"rd{args.dim}_BDF2"
        f"_{args.method}"
        f"_eta{args.eta:g}"
        f"_h{h:g}_T{args.T:g}"
    )

    out = Path(args.out)/tag

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    logfile = out/"newton_log.jsonl"

    if (
        logfile.exists()
        or (out/"summary.json").exists()
    ):

        raise RuntimeError(
            f"Existing results: {out}"
        )

    (out/"config.json").write_text(
        json.dumps(
            vars(args),indent=2
        )
    )

    counters = {
        "newton_corrections":0,
        "accepted_corrections":0,
        "failed_corrections":0,
        "gmres_iterations":0,
        "gmres_matvecs":0,
        "scaling_matvecs":0,
        "verification_matvecs":0,
        "total_matvecs":0,
        "immediate_acceptances":0,
        "warm_initializations":0,
        "line_search_failures":0,
        "line_search_backtracks":0,
        "line_search_evaluations":0,
        "residual_evaluations":0,
        "jacobian_evaluations":0,
        "step_retries":0,
        "linear_runtime_seconds":0.0,
        "fallbacks":0
    }

    temporal_memory = {}

    sequential_memory = None

    completed = 0

    failure_reason = ""

    print("="*75)
    print("G15 CLASSICAL BENCHMARK")
    print("="*75)
    print("Configuration:",tag)
    print("Dimension:",args.dim)
    print("Newton tolerance:",args.newton_tol)
    print("Time steps:",N)

    for n in range(1,N+1):

        yp = Y[n-1]

        ym = (
            Y[n-2]
            if n >= 2 else None
        )

        Fraw,Jraw = make_system(
            model,n,h,yp,ym
        )

        def F(z):

            counters[
                "residual_evaluations"
            ] += 1

            return Fraw(z)

        def Jfun(z):

            counters[
                "jacobian_evaluations"
            ] += 1

            return Jraw(z)

        step_success = False

        retries = (
            0 if args.method == "direct"
            else args.max_step_retries
        )

        for retry in range(retries+1):

            failure_reason = ""

            if retry > 0:

                counters["step_retries"] += 1

            z = yp.copy()

            pending_memory = {}

            # Failed steps never modify committed
            # memory. A retry starts without
            # transferred parameters.

            pending_sequential = (
                sequential_memory
                if retry == 0 else None
            )

            for k in range(
                args.newton_maxiter
            ):

                f = F(z)

                fn = float(
                    np.linalg.norm(f)
                )

                if not np.isfinite(fn):

                    failure_reason = (
                        "nonfinite_residual"
                    )

                    break

                if fn <= args.newton_tol:

                    step_success = True

                    break

                J = Jfun(z)

                b = -f

                source = None

                if args.method == "gmres_sequential":

                    source = pending_sequential

                elif (
                    args.method == "gmres_temporal"
                    and retry == 0
                ):

                    source = temporal_memory.get(k)

                delta,m = solve_linear(
                    J,b,
                    args.eta,
                    args.method,
                    source,
                    args.restart,
                    args.max_cycles
                )

                counters[
                    "newton_corrections"
                ] += 1

                for key in [
                    "gmres_iterations",
                    "gmres_matvecs",
                    "scaling_matvecs",
                    "verification_matvecs",
                    "total_matvecs",
                    "linear_runtime_seconds",
                    "fallbacks"
                ]:

                    counters[key] += m[key]

                counters[
                    "immediate_acceptances"
                ] += m["immediate_acceptance"]

                counters[
                    "warm_initializations"
                ] += m["warm_used"]

                row = {
                    "step":n,
                    "time":float(times[n]),
                    "newton_iter":k+1,
                    "step_retry":retry,
                    "method":args.method,
                    "eta":args.eta,
                    "nonlinear_residual":fn,
                    **m
                }

                if delta is None:

                    counters[
                        "failed_corrections"
                    ] += 1

                    failure_reason = (
                        "linear_solver_failure"
                    )

                    row["line_search_accepted"] = 0

                    with logfile.open("a") as file:

                        file.write(
                            json.dumps(row)+"\n"
                        )

                    break

                counters[
                    "accepted_corrections"
                ] += 1

                # =====================================
                # Armijo residual line search
                # =====================================

                ls = 1.0

                line_success = False

                while ls >= 1/4096:

                    trial = z+ls*delta

                    trial_norm = float(
                        np.linalg.norm(
                            F(trial)
                        )
                    )

                    counters[
                        "line_search_evaluations"
                    ] += 1

                    if (
                        np.isfinite(trial_norm)
                        and trial_norm
                        <= (1-1e-4*ls)*fn
                    ):

                        line_success = True

                        break

                    ls *= 0.5

                    counters[
                        "line_search_backtracks"
                    ] += 1

                row["linesearch"] = ls

                row["line_search_accepted"] = int(
                    line_success
                )

                row["nonlinear_residual_after"] = (
                    trial_norm
                    if np.isfinite(trial_norm)
                    else None
                )

                with logfile.open("a") as file:

                    file.write(
                        json.dumps(row)+"\n"
                    )

                if not line_success:

                    counters[
                        "line_search_failures"
                    ] += 1

                    failure_reason = (
                        "line_search_failure"
                    )

                    break

                z = trial

                # Store the unscaled Newton
                # correction, not the damped step.

                pending_memory[k] = delta.copy()

                pending_sequential = delta.copy()

                if trial_norm <= args.newton_tol:

                    step_success = True

                    break

            if step_success:

                final_residual = float(
                    np.linalg.norm(F(z))
                )

                assert (
                    final_residual
                    <= args.newton_tol
                )

                Y[n] = z

                residuals[n] = final_residual

                temporal_memory = {
                    k:v.copy()
                    for k,v
                    in pending_memory.items()
                }

                sequential_memory = (
                    pending_sequential
                )

                completed = n

                failure_reason = ""

                break

            if not failure_reason:

                failure_reason = (
                    "newton_maxiter"
                )

        if not step_success:

            print(
                "FAILED STEP:",
                n,failure_reason,
                flush=True
            )

            break

        if n%25 == 0 or n == N:

            print(
                f"STEP {n}/{N}",
                f"residual={residuals[n]:.4e}",
                f"GMRES iterations="
                f"{counters['gmres_iterations']}",
                f"matvecs="
                f"{counters['total_matvecs']}",
                flush=True
            )

    # =================================================
    # 5. Save trajectory and summary
    # =================================================

    np.savez_compressed(
        out/"trajectory.npz",
        time=times[:completed+1],
        states=Y[:completed+1],
        nonlinear_residuals=
            residuals[:completed+1]
    )

    if logfile.exists():

        rows = [
            json.loads(line)
            for line in
            logfile.read_text().splitlines()
        ]

        keys = list(dict.fromkeys(
            key
            for row in rows
            for key in row
        ))

        with (out/"newton_log.csv").open(
            "w",newline=""
        ) as file:

            writer = csv.DictWriter(
                file,fieldnames=keys
            )

            writer.writeheader()

            writer.writerows(rows)

    summary = {
        **vars(args),
        "N":N,
        "actual_h":h,
        "success":int(completed == N),
        "steps_requested":N,
        "steps_completed":completed,
        "max_nonlinear_residual":
            float(np.max(
                residuals[:completed+1]
            )),
        **counters,
        "failure_reason":failure_reason,
        "runtime_seconds":
            time.perf_counter()-start
    }

    assert summary["fallbacks"] == 0

    assert summary["total_matvecs"] == (
        summary["gmres_matvecs"]
        +summary["scaling_matvecs"]
        +summary["verification_matvecs"]
    )

    assert summary["newton_corrections"] == (
        summary["accepted_corrections"]
        +summary["failed_corrections"]
    )

    (out/"summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        )
    )

    print("\nFINAL SUMMARY")

    print(
        json.dumps(summary,indent=2)
    )

    print("\nG15 JOB COMPLETED")

    return summary


# =====================================================
# 6. Arguments
# =====================================================

def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--dim",type=int,required=True
    )

    p.add_argument(
        "--method",
        choices=[
            "direct",
            "gmres_zero",
            "gmres_sequential",
            "gmres_temporal"
        ],
        required=True
    )

    p.add_argument(
        "--eta",type=float,default=0.9
    )

    p.add_argument(
        "--h",type=float,default=0.02
    )

    p.add_argument(
        "--T",type=float,default=2.0
    )

    p.add_argument(
        "--newton-tol",
        type=float,default=1e-9
    )

    p.add_argument(
        "--newton-maxiter",
        type=int,default=25
    )

    p.add_argument(
        "--max-step-retries",
        type=int,default=3
    )

    p.add_argument(
        "--restart",type=int,default=30
    )

    p.add_argument(
        "--max-cycles",type=int,default=100
    )

    p.add_argument(
        "--out",default="results_g15"
    )

    return p.parse_args()


if __name__ == "__main__":

    integrate(parse_args())

