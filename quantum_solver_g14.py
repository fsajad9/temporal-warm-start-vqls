import time
import json
import numpy as np

from quantum_objective_g14 import (
    QuantumObjective,
    vqls_matrices
)

from quantum_tomography_g14 import (
    FiniteShotTomography,
    exact_density,
    real_direction
)


# =====================================================
# 1. Residual-optimal scaling
# =====================================================

def scaled_correction(J,b,u):

    d = len(b)
    D = len(u)

    Jp = np.eye(D)
    Jp[:d,:d] = J

    bp = np.zeros(D)
    bp[:d] = b

    v = Jp@u

    denom = float(v@v)

    if denom <= 1e-30:
        raise FloatingPointError(
            "Degenerate correction direction"
        )

    scale = float(v@bp)/denom

    delta = scale*u[:d]

    rho = (
        np.linalg.norm(J@delta-b)
        /np.linalg.norm(b)
    )

    rho_padded = (
        np.linalg.norm(scale*v-bp)
        /np.linalg.norm(bp)
    )

    return (
        delta,
        float(rho),
        float(rho_padded),
        scale
    )


# =====================================================
# 2. Custom Adam
# =====================================================

class CustomAdam:

    def __init__(
        self,
        shape,
        lr=0.03,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8
    ):

        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0

    def update(self,theta,grad):

        self.t += 1

        self.m = (
            self.beta1*self.m
            +(1-self.beta1)*grad
        )

        self.v = (
            self.beta2*self.v
            +(1-self.beta2)*grad**2
        )

        mh = self.m/(
            1-self.beta1**self.t
        )

        vh = self.v/(
            1-self.beta2**self.t
        )

        theta = theta-self.lr*mh/(
            np.sqrt(vh)+self.eps
        )

        return (
            (theta+np.pi)%(2*np.pi)
            -np.pi
        )


# =====================================================
# 3. G14 quantum linear solver
# =====================================================

class QuantumSolverG14:

    def __init__(
        self,
        layers=3,
        shots=None,
        p1=0.0,
        p2=0.0,
        noise_model="depolarizing",
        seed=11,
        lr=0.03,
        max_updates=100,
        max_restarts=2
    ):

        self.layers = layers
        self.shots = shots
        self.p1 = p1
        self.p2 = p2
        self.noise_model = noise_model
        self.seed = seed
        self.lr = lr
        self.max_updates = max_updates
        self.max_restarts = max_restarts

    def solve(
        self,
        J,
        b,
        eta,
        theta_init=None,
        system_id=0
    ):

        start = time.perf_counter()

        J = np.asarray(J,dtype=float)
        b = np.asarray(b,dtype=float)

        if not 0 < eta < 1:
            raise ValueError("Invalid eta")

        if np.linalg.norm(b) == 0:
            raise ValueError(
                "Zero RHS must be handled externally"
            )

        H,G,n = vqls_matrices(J,b)

        shape = (
            self.layers,n,3
        )

        if theta_init is not None:

            theta_init = np.asarray(
                theta_init,dtype=float
            )

            assert theta_init.shape == shape

        obj = QuantumObjective(
            n=n,
            shots=self.shots,
            seed=self.seed+10007*system_id,
            p1=self.p1,
            p2=self.p2,
            noise_model=self.noise_model
        )

        obj.set_matrices(H,G)

        tomo = None

        if self.shots is not None:

            tomo = FiniteShotTomography(
                n=n,
                shots=self.shots,
                seed=(
                    self.seed
                    +10007*system_id
                    +1000003
                ),
                p1=self.p1,
                p2=self.p2,
                noise_model=self.noise_model
            )

        readout_circuits = 0
        readout_shots = 0
        optimizer_steps = 0
        invalid_costs = 0
        out_of_range_costs = 0

        best_rho = np.inf
        initial_rho = None

        history = []
        accepted = False

        delta_result = None
        theta_result = None

        final_rho = np.nan
        final_rho_padded = np.nan

        failure_reason = "budget_exhausted"

        attempt_seeds = []

        for attempt in range(
            self.max_restarts+1
        ):

            attempt_seed = (
                self.seed
                +10007*system_id
                +attempt
            )

            attempt_seeds.append(
                attempt_seed
            )

            rng = np.random.default_rng(
                attempt_seed
            )

            warm_used = (
                attempt == 0
                and theta_init is not None
            )

            if warm_used:

                theta = theta_init.copy()

            else:

                theta = rng.uniform(
                    -np.pi,np.pi,
                    size=shape
                )

            adam = CustomAdam(
                shape,lr=self.lr
            )

            for k in range(
                self.max_updates+1
            ):

                # -------------------------------------
                # Readout and residual precheck
                # -------------------------------------

                if self.shots is None:

                    rho_state = exact_density(
                        theta,n,
                        self.p1,self.p2,
                        self.noise_model
                    )

                    u,leading = real_direction(
                        rho_state
                    )

                    readout_circuits += 1

                else:

                    u,leading,rho_state = (
                        tomo.direction(theta)
                    )

                    readout_circuits = (
                        tomo.circuit_calls
                    )

                    readout_shots = (
                        tomo.total_shots
                    )

                delta,rho,rho_pad,scale = (
                    scaled_correction(
                        J,b,u
                    )
                )

                if initial_rho is None:
                    initial_rho = rho

                best_rho = min(
                    best_rho,rho
                )

                row = {
                    "attempt":attempt,
                    "iteration":k,
                    "rho":rho,
                    "rho_padded":rho_pad,
                    "leading_eigenvalue":leading,
                    "warm_used":int(warm_used),
                    "accepted":int(rho <= eta),
                    "cost":None,
                    "gradient_norm":None
                }

                # -------------------------------------
                # Accept only using original residual
                # -------------------------------------

                if rho <= eta:

                    accepted = True

                    delta_result = delta.copy()
                    theta_result = theta.copy()

                    final_rho = rho
                    final_rho_padded = rho_pad

                    failure_reason = ""

                    history.append(row)

                    break

                if k == self.max_updates:

                    history.append(row)

                    break

                # -------------------------------------
                # Objective and gradient
                # -------------------------------------

                C,f,g = obj.cost(theta)

                if not np.isfinite(C):

                    invalid_costs += 1

                    row["invalid_cost"] = 1

                    history.append(row)

                    failure_reason = (
                        "invalid_sampled_cost"
                    )

                    break

                row["cost"] = float(C)

                if C < 0 or C > 1:
                    out_of_range_costs += 1

                grad = obj.gradient(
                    theta,f,g
                )

                if not np.all(
                    np.isfinite(grad)
                ):

                    history.append(row)

                    failure_reason = (
                        "invalid_gradient"
                    )

                    break

                row["gradient_norm"] = float(
                    np.linalg.norm(grad)
                )

                theta = adam.update(
                    theta,grad
                )

                optimizer_steps += 1

                history.append(row)

            if accepted:
                break

        diag = obj.diagnostics()

        metrics = {
            **diag,
            "accepted":int(accepted),
            "eta":float(eta),
            "initial_rho":float(initial_rho),
            "rho":float(final_rho),
            "rho_padded":float(final_rho_padded),
            "best_rho":float(best_rho),
            "optimizer_steps":optimizer_steps,
            "restarts":attempt,
            "attempt_seeds":attempt_seeds,
            "immediate_acceptance":int(
                accepted
                and optimizer_steps == 0
                and attempt == 0
            ),
            "warm_initialized":int(
                theta_init is not None
            ),
            "invalid_costs":invalid_costs,
            "out_of_range_costs":
                out_of_range_costs,
            "readout_circuits":
                readout_circuits,
            "readout_shots":
                readout_shots,
            "total_circuits":
                diag["total_circuits"]
                +readout_circuits,
            "total_shots":
                diag["total_shots"]
                +readout_shots,
            "fallbacks":0,
            "failure_reason":failure_reason,
            "runtime_seconds":
                time.perf_counter()-start
        }

        return (
            delta_result,
            theta_result,
            metrics,
            history
        )


# =====================================================
# 4. Smoke test
# =====================================================

def validate():

    print("="*75)
    print("G14 FULL SOLVER SMOKE TEST")
    print("="*75)

    J = np.array([
        [1.2,0.1,-0.05],
        [0.2,0.9,0.1],
        [-0.1,0.05,1.1]
    ])

    b = np.array([
        0.5,-0.3,0.7
    ])

    J2 = J+np.array([
        [0.002,0.001,0.0],
        [0.0,-0.001,0.002],
        [0.001,0.0,0.001]
    ])

    b2 = b+np.array([
        0.005,-0.003,0.002
    ])

    configs = [
        ("ideal_analytic",
         None,0.0,0.0,"depolarizing"),

        ("low_dep_analytic",
         None,1e-4,1e-3,"depolarizing"),

        ("moderate_dep_analytic",
         None,1e-3,1e-2,"depolarizing"),

        ("ideal_shots1024",
         1024,0.0,0.0,"depolarizing"),

        ("moderate_dep_shots1024",
         1024,1e-3,1e-2,"depolarizing"),

        ("moderate_amp_shots1024",
         1024,1e-3,1e-2,"amplitude_damping")
    ]

    results = []

    for label,shots,p1,p2,model in configs:

        print("\nCONFIGURATION:",label,flush=True)

        solver = QuantumSolverG14(
            layers=3,
            shots=shots,
            p1=p1,
            p2=p2,
            noise_model=model,
            seed=11,
            lr=0.03,
            max_updates=30,
            max_restarts=1
        )

        eta = 0.5

        # Generate source parameters independently

        delta,theta,source,history = (
            solver.solve(
                J,b,eta,
                system_id=0
            )
        )

        print(
            "SOURCE:",
            "accepted=",source["accepted"],
            "rho=",source["rho"],
            "updates=",source["optimizer_steps"],
            "circuits=",source["total_circuits"],
            "shots=",source["total_shots"],
            flush=True
        )

        results.append({
            "configuration":label,
            "method":"source",
            **source
        })

        if not source["accepted"]:

            print(
                "SOURCE FAILED: "
                "target pair skipped",
                flush=True
            )

            continue

        for method,init in [
            ("random",None),
            ("temporal",theta)
        ]:

            delta2,theta2,m,hist = (
                solver.solve(
                    J2,b2,eta,
                    theta_init=init,
                    system_id=1
                )
            )

            if m["accepted"]:

                checked = (
                    np.linalg.norm(
                        J2@delta2-b2
                    )
                    /np.linalg.norm(b2)
                )

                assert checked <= eta+1e-12

                assert abs(
                    checked-m["rho"]
                ) < 1e-12

            else:

                assert delta2 is None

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

                assert (
                    m["readout_circuits"]%9
                    == 0
                )

            else:

                assert m["total_shots"] == 0

            if m["immediate_acceptance"]:

                assert m["optimizer_steps"] == 0
                assert m["gradient_circuits"] == 0
                assert m["objective_circuits"] == 0

            print(
                f"{method:10s}",
                "accepted=",m["accepted"],
                "initial_rho=",m["initial_rho"],
                "rho=",m["rho"],
                "updates=",m["optimizer_steps"],
                "circuits=",m["total_circuits"],
                "shots=",m["total_shots"],
                "immediate=",m["immediate_acceptance"],
                "runtime=",m["runtime_seconds"],
                flush=True
            )

            results.append({
                "configuration":label,
                "method":method,
                **m
            })

    with open(
        "g14_solver_smoke.json","w"
    ) as f:

        json.dump(
            results,f,indent=2
        )

    print("\nSMOKE SUMMARY")

    print("Recorded runs:",len(results))

    print(
        "Successful solves:",
        sum(r["accepted"] for r in results)
    )

    print(
        "Failed solves:",
        sum(
            1-r["accepted"]
            for r in results
        )
    )

    print(
        "Classical fallbacks:",
        sum(
            r["fallbacks"]
            for r in results
        )
    )

    print(
        "\nG14 SOLVER SMOKE CHECKS PASSED"
    )


if __name__ == "__main__":

    validate()

