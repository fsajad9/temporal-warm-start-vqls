import argparse
import json
import time
import numpy as np

from pathlib import Path

from run_custom_g13 import (
    exact_solution,
    rhs,
    jac,
    gl_weights
)

from quantum_solver_g14 import (
    QuantumSolverG14
)


# =====================================================
# 1. Arguments
# =====================================================

def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--regularity",
        choices=["smooth","singular"],
        required=True
    )

    p.add_argument(
        "--alpha",type=float,required=True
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
            "random",
            "matched"
        ],
        required=True
    )

    p.add_argument(
        "--eta",type=float,default=0.5
    )

    p.add_argument(
        "--seed",type=int,default=11
    )

    p.add_argument(
        "--shots",type=int,default=0
    )

    p.add_argument(
        "--p1",type=float,default=0.0
    )

    p.add_argument(
        "--p2",type=float,default=0.0
    )

    p.add_argument(
        "--noise-model",
        default="depolarizing"
    )

    p.add_argument(
        "--layers",type=int,default=3
    )

    p.add_argument(
        "--lr",type=float,default=0.03
    )

    p.add_argument(
        "--max-updates",type=int,default=100
    )

    p.add_argument(
        "--max-restarts",type=int,default=2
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
        "--out",default="results_g14_e2e"
    )

    return p.parse_args()


# =====================================================
# 2. JSON logging
# =====================================================

def clean(obj):

    if isinstance(obj,dict):

        return {
            k:clean(v)
            for k,v in obj.items()
        }

    if isinstance(obj,(list,tuple)):

        return [clean(v) for v in obj]

    if isinstance(obj,np.generic):

        return clean(obj.item())

    if isinstance(obj,float):

        return obj if np.isfinite(obj) else None

    return obj


def append_json(path,row):

    with path.open("a") as f:

        f.write(
            json.dumps(
                clean(row),
                allow_nan=False
            )+"\n"
        )

        f.flush()


# =====================================================
# 3. Main integration
# =====================================================

def integrate(args):

    start = time.perf_counter()

    N = int(round(args.T/args.h))

    h = args.T/N

    alpha = args.alpha

    t = np.linspace(
        0,args.T,N+1
    )

    d = 3

    Y0 = np.ones(d)

    I = np.eye(d)

    Y = np.full(
        (N+1,d),np.nan
    )

    Y[0] = Y0

    residuals = np.full(
        N+1,np.nan
    )

    residuals[0] = 0.0

    weights = gl_weights(N,alpha)

    assert len(weights) >= N+1

    shots = (
        None if args.shots == 0
        else args.shots
    )

    classical = (
        args.method == "classical"
    )

    if classical:

        solver = None

    else:

        solver = QuantumSolverG14(
            layers=args.layers,
            shots=shots,
            p1=args.p1,
            p2=args.p2,
            noise_model=args.noise_model,
            seed=args.seed,
            lr=args.lr,
            max_updates=args.max_updates,
            max_restarts=args.max_restarts
        )

    name = (
        f"{args.regularity}"
        f"_alpha{alpha:g}"
        f"_h{h:g}"
        f"_N{N}"
        f"_{args.method}"
        f"_eta{args.eta:g}"
        f"_{args.noise_model}"
        f"_p1{args.p1:g}"
        f"_p2{args.p2:g}"
        f"_shots{args.shots}"
        f"_seed{args.seed}"
    )

    out = Path(args.out)/name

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
        "line_search_failures":0,
        "line_search_backtracks":0,
        "optimizer_steps":0,
        "immediate_acceptances":0,
        "temporal_initializations":0,
        "temporal_immediate_acceptances":0,
        "vqls_restarts":0,
        "step_retries":0,
        "objective_circuits":0,
        "gradient_circuits":0,
        "readout_circuits":0,
        "total_circuits":0,
        "total_shots":0,
        "invalid_costs":0,
        "out_of_range_costs":0,
        "fallbacks":0
    }

    memory = {}

    completed = 0

    failure_reason = ""

    h_alpha = h**alpha

    print("="*75)
    print("G14 END-TO-END INTEGRATION")
    print("="*75)
    print("Configuration:",name)
    print("Time steps:",N)
    print("Output:",out)

    # =================================================
    # Time integration
    # =================================================

    for n in range(1,N+1):

        tn = t[n]

        history = Y0-np.einsum(
            "i,ij->j",
            weights[1:n+1],
            Y[n-1::-1]-Y0,
            optimize=False
        )

        def F(z):

            return (
                z
                -h_alpha*rhs(
                    tn,z,alpha,args.regularity
                )
                -history
            )

        def Jfun(z):

            return (
                I-h_alpha*jac(
                    tn,z,alpha,args.regularity
                )
            )

        step_success = False

        retries = (
            0 if classical
            else args.max_step_retries
        )

        for retry in range(retries+1):

            if retry > 0:

                counters["step_retries"] += 1

            z = Y[n-1].copy()

            pending_memory = {}

            for k in range(
                args.newton_maxiter
            ):

                f = F(z)

                fn = float(
                    np.linalg.norm(f)
                )

                if not np.isfinite(fn):

                    failure_reason = (
                        "nonfinite_nonlinear_residual"
                    )

                    break

                if fn <= args.newton_tol:

                    step_success = True

                    break

                J = Jfun(z)

                b = -f

                counters[
                    "newton_corrections"
                ] += 1

                theta = None

                theta_init = None

                # =====================================
                # Classical reference only
                # =====================================

                if classical:

                    try:

                        delta = np.linalg.solve(
                            J,b
                        )

                    except np.linalg.LinAlgError:

                        failure_reason = (
                            "classical_reference_failure"
                        )

                        counters[
                            "failed_corrections"
                        ] += 1

                        break

                    rho = float(
                        np.linalg.norm(
                            J@delta-b
                        )/fn
                    )

                    m = {
                        "accepted":1,
                        "rho":rho,
                        "initial_rho":None,
                        "optimizer_steps":0,
                        "immediate_acceptance":0,
                        "restarts":0,
                        "objective_circuits":0,
                        "gradient_circuits":0,
                        "readout_circuits":0,
                        "total_circuits":0,
                        "total_shots":0,
                        "invalid_costs":0,
                        "out_of_range_costs":0,
                        "fallbacks":0,
                        "failure_reason":""
                    }

                # =====================================
                # Quantum correction
                # =====================================

                else:

                    if (
                        args.method == "matched"
                        and retry == 0
                        and k in memory
                    ):

                        theta_init = memory[k].copy()

                        counters[
                            "temporal_initializations"
                        ] += 1

                    # Unique deterministic seed index
                    # for each step, Newton iteration,
                    # and retry.

                    system_id = (
                        (n-1)
                        *(args.max_step_retries+1)
                        *args.newton_maxiter
                        +retry*args.newton_maxiter
                        +k
                    )

                    delta,theta,m,hist = solver.solve(
                        J,b,args.eta,
                        theta_init=theta_init,
                        system_id=system_id
                    )

                    assert m["fallbacks"] == 0

                    assert m["total_circuits"] == (
                        m["objective_circuits"]
                        +m["gradient_circuits"]
                        +m["readout_circuits"]
                    )

                    if shots is not None:

                        assert m["total_shots"] == (
                            shots*m["total_circuits"]
                        )

                    else:

                        assert m["total_shots"] == 0

                    if m["accepted"]:

                        assert delta is not None

                        rho_check = (
                            np.linalg.norm(
                                J@delta-b
                            )/fn
                        )

                        assert (
                            rho_check
                            <= args.eta+1e-12
                        )

                        assert abs(
                            rho_check-m["rho"]
                        ) < 1e-12

                # =====================================
                # Accumulate all costs, including
                # unsuccessful corrections
                # =====================================

                for key in [
                    "optimizer_steps",
                    "objective_circuits",
                    "gradient_circuits",
                    "readout_circuits",
                    "total_circuits",
                    "total_shots",
                    "invalid_costs",
                    "out_of_range_costs",
                    "fallbacks"
                ]:

                    counters[key] += m[key]

                counters[
                    "vqls_restarts"
                ] += m["restarts"]

                counters[
                    "immediate_acceptances"
                ] += m["immediate_acceptance"]

                if (
                    theta_init is not None
                    and m["immediate_acceptance"]
                ):

                    counters[
                        "temporal_immediate_acceptances"
                    ] += 1

                row = {
                    "step":n,
                    "time":float(tn),
                    "newton_iter":k,
                    "step_retry":retry,
                    "method":args.method,
                    "nonlinear_residual":fn,
                    "condition_number":
                        float(np.linalg.cond(J)),
                    "temporal_used":
                        int(theta_init is not None),
                    **m
                }

                if (
                    delta is None
                    or not m["accepted"]
                ):

                    counters[
                        "failed_corrections"
                    ] += 1

                    failure_reason = (
                        m["failure_reason"]
                        or "vqls_failure"
                    )

                    row[
                        "line_search_accepted"
                    ] = 0

                    append_json(
                        logfile,row
                    )

                    break

                counters[
                    "accepted_corrections"
                ] += 1

                # =====================================
                # Residual Armijo line search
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

                row["line_search"] = ls

                row[
                    "line_search_accepted"
                ] = int(line_success)

                row[
                    "nonlinear_residual_after"
                ] = trial_norm

                append_json(
                    logfile,row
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

                if theta is not None:

                    pending_memory[k] = theta.copy()

                if trial_norm <= args.newton_tol:

                    step_success = True

                    break

            # =========================================
            # Commit only converged time steps
            # =========================================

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

                completed = n

                memory = {
                    k:v.copy()
                    for k,v
                    in pending_memory.items()
                }

                failure_reason = ""

                break

            if not failure_reason:

                failure_reason = (
                    "newton_maxiter"
                )

        if not step_success:

            print(
                "STEP FAILED:",
                n,failure_reason,
                flush=True
            )

            break

        if n%10 == 0 or n == N:

            print(
                f"STEP {n}/{N}",
                f"residual={residuals[n]:.4e}",
                f"circuits={counters['total_circuits']:,}",
                f"shots={counters['total_shots']:,}",
                f"updates={counters['optimizer_steps']:,}",
                f"elapsed={time.perf_counter()-start:.2f}",
                flush=True
            )

    # =================================================
    # 4. Accuracy and trajectory
    # =================================================

    valid_t = t[:completed+1]

    valid_Y = Y[:completed+1]

    exact_Y = np.array([
        exact_solution(
            tn,alpha,args.regularity
        )
        for tn in valid_t
    ])

    errors = np.linalg.norm(
        valid_Y-exact_Y,
        axis=1
    )

    np.savez_compressed(
        out/"trajectory.npz",
        time=valid_t,
        states=valid_Y,
        exact_states=exact_Y,
        errors=errors,
        nonlinear_residuals=
            residuals[:completed+1]
    )

    summary = {
        **vars(args),
        "N":N,
        "actual_h":h,
        "success":int(completed == N),
        "steps_requested":N,
        "steps_completed":completed,
        "max_error":
            float(np.max(errors)),
        "final_error":
            float(errors[-1]),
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

    assert summary["total_circuits"] == (
        summary["objective_circuits"]
        +summary["gradient_circuits"]
        +summary["readout_circuits"]
    )

    (out/"summary.json").write_text(
        json.dumps(
            clean(summary),
            indent=2,
            allow_nan=False
        )
    )

    print("\nFINAL SUMMARY")

    print(
        json.dumps(
            clean(summary),
            indent=2
        )
    )

    print("\nG14 E2E JOB COMPLETED")

    return summary


if __name__ == "__main__":

    integrate(parse_args())

