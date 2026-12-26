import itertools
import numpy as np
import pennylane as qml

from quantum_noise_g14 import noisy_ansatz

from quantum_tomography_g14 import (
    pauli_matrix,
    rotate_measurement_basis,
    exact_density
)


# =====================================================
# 1. Pauli decomposition
# =====================================================

def pauli_decomposition(M, tol=1e-12):

    M = np.asarray(M, dtype=complex)

    D = M.shape[0]
    n = int(round(np.log2(D)))

    assert M.shape == (D,D)
    assert D == 2**n

    assert np.allclose(
        M, M.conj().T
    )

    coefficients = {}

    for word in itertools.product(
        "IXYZ", repeat=n
    ):

        P = pauli_matrix(word)

        c = np.trace(P@M)/D

        assert abs(c.imag) < 1e-10

        if abs(c.real) > tol:

            coefficients[word] = float(
                c.real
            )

    return coefficients


# =====================================================
# 2. Qubit-wise commuting measurement groups
# =====================================================

def compatible(word, basis):

    return all(
        a == "I"
        or b == "I"
        or a == b
        for a,b in zip(word,basis)
    )


def measurement_groups(words, n):

    identity = tuple("I"*n)

    words = [
        w for w in words
        if w != identity
    ]

    words.sort(
        key=lambda w: (
            -sum(c != "I" for c in w),
            w
        )
    )

    groups = []

    for word in words:

        assigned = False

        for group in groups:

            if compatible(
                word,group["basis"]
            ):

                group["basis"] = tuple(
                    b if a == "I" else a
                    for a,b in zip(
                        word,group["basis"]
                    )
                )

                group["words"].append(word)

                assigned = True
                break

        if not assigned:

            groups.append({
                "basis": word,
                "words": [word]
            })

    for group in groups:

        group["basis"] = tuple(
            "Z" if c == "I" else c
            for c in group["basis"]
        )

    return groups


# =====================================================
# 3. VQLS objective
# =====================================================

class QuantumObjective:

    def __init__(
        self,
        n,
        shots=None,
        seed=11,
        p1=0.0,
        p2=0.0,
        noise_model="depolarizing"
    ):

        self.n = int(n)
        self.D = 2**self.n

        self.shots = (
            None if shots is None
            else int(shots)
        )

        if self.shots is not None:
            assert self.shots > 0

        self.wires = list(range(n))

        self.p1 = p1
        self.p2 = p2
        self.noise_model = noise_model

        self.objective_circuits = 0
        self.gradient_circuits = 0

        self.objective_shots = 0
        self.gradient_shots = 0

        self.objective_evaluations = 0
        self.gradient_evaluations = 0

        self.dev = qml.device(
            "default.mixed",
            wires=n,
            seed=seed
        )

        @qml.qnode(self.dev)
        def analytic(theta,M):

            noisy_ansatz(
                theta,self.wires,
                p1=self.p1,
                p2=self.p2,
                noise_model=self.noise_model
            )

            return qml.expval(
                qml.Hermitian(
                    M,wires=self.wires
                )
            )

        @qml.qnode(self.dev)
        def sampled(theta,basis):

            noisy_ansatz(
                theta,self.wires,
                p1=self.p1,
                p2=self.p2,
                noise_model=self.noise_model
            )

            rotate_measurement_basis(
                basis,self.wires
            )

            return qml.sample(
                wires=self.wires
            )

        self.analytic = analytic

        self.sampled = (
            None if self.shots is None
            else qml.set_shots(
                sampled,
                shots=self.shots
            )
        )

    def set_matrices(self,H,G):

        self.H = np.asarray(
            H,dtype=float
        )

        self.G = np.asarray(
            G,dtype=float
        )

        assert self.H.shape == (
            self.D,self.D
        )

        assert self.G.shape == (
            self.D,self.D
        )

        assert np.allclose(
            self.H,self.H.T
        )

        assert np.allclose(
            self.G,self.G.T
        )

        eigG = np.linalg.eigvalsh(
            self.G
        )

        self.g_min = float(eigG.min())
        self.g_max = float(eigG.max())

        assert self.g_min > 0

        self.h_coeff = pauli_decomposition(
            self.H
        )

        self.g_coeff = pauli_decomposition(
            self.G
        )

        words = set(self.h_coeff)
        words.update(self.g_coeff)

        self.groups = measurement_groups(
            words,self.n
        )

        self.identity = tuple(
            "I"*self.n
        )

    def count(self,circuits,kind):

        shots = (
            0 if self.shots is None
            else circuits*self.shots
        )

        if kind == "objective":

            self.objective_circuits += circuits
            self.objective_shots += shots

        elif kind == "gradient":

            self.gradient_circuits += circuits
            self.gradient_shots += shots

        else:

            raise ValueError(
                "Unknown evaluation type"
            )

    def evaluate_fg(
        self,theta,kind="objective"
    ):

        if self.shots is None:

            f = float(
                self.analytic(
                    theta,self.H
                )
            )

            g = float(
                self.analytic(
                    theta,self.G
                )
            )

            self.count(2,kind)

            return f,g

        expectations = {
            self.identity: 1.0
        }

        for group in self.groups:

            samples = np.asarray(
                self.sampled(
                    theta,group["basis"]
                )
            ).reshape(
                self.shots,self.n
            )

            self.count(1,kind)

            signs = (
                1.0-2.0*samples.astype(float)
            )

            for word in group["words"]:

                active = [
                    i for i,c in enumerate(word)
                    if c != "I"
                ]

                expectations[word] = float(
                    np.prod(
                        signs[:,active],
                        axis=1
                    ).mean()
                )

        f = sum(
            c*expectations[w]
            for w,c in self.h_coeff.items()
        )

        g = sum(
            c*expectations[w]
            for w,c in self.g_coeff.items()
        )

        return float(f),float(g)

    def cost(self,theta):

        self.objective_evaluations += 1

        f,g = self.evaluate_fg(
            theta,kind="objective"
        )

        # Do not silently clip sampled
        # numerator or denominator.

        if not (
            np.isfinite(f)
            and np.isfinite(g)
            and g > 1e-14
        ):

            return np.nan,f,g

        return f/g,f,g

    def gradient(self,theta,f,g):

        self.gradient_evaluations += 1

        if not (
            np.isfinite(f)
            and np.isfinite(g)
            and g > 1e-14
        ):

            raise FloatingPointError(
                "Invalid objective denominator"
            )

        grad = np.zeros_like(
            theta,dtype=float
        )

        for idx in np.ndindex(theta.shape):

            plus = theta.copy()
            minus = theta.copy()

            plus[idx] += np.pi/2
            minus[idx] -= np.pi/2

            fp,gp = self.evaluate_fg(
                plus,kind="gradient"
            )

            fm,gm = self.evaluate_fg(
                minus,kind="gradient"
            )

            df = 0.5*(fp-fm)
            dg = 0.5*(gp-gm)

            grad[idx] = (
                g*df-f*dg
            )/(g*g)

        return grad

    def diagnostics(self):

        return {
            "measurement_groups": len(self.groups),
            "objective_evaluations":
                self.objective_evaluations,
            "gradient_evaluations":
                self.gradient_evaluations,
            "objective_circuits":
                self.objective_circuits,
            "gradient_circuits":
                self.gradient_circuits,
            "objective_shots":
                self.objective_shots,
            "gradient_shots":
                self.gradient_shots,
            "total_circuits":
                self.objective_circuits
                + self.gradient_circuits,
            "total_shots":
                self.objective_shots
                + self.gradient_shots
        }


# =====================================================
# 4. Construct VQLS matrices
# =====================================================

def vqls_matrices(J,b):

    J = np.asarray(J,dtype=float)
    b = np.asarray(b,dtype=float)

    d = len(b)

    assert J.shape == (d,d)

    n = max(
        1,int(np.ceil(np.log2(d)))
    )

    D = 2**n

    Jp = np.eye(D)
    Jp[:d,:d] = J

    bp = np.zeros(D)
    bp[:d] = b

    assert np.linalg.norm(bp) > 0

    A = Jp/np.linalg.norm(Jp,2)

    bh = bp/np.linalg.norm(bp)

    H = A.T@(
        np.eye(D)-np.outer(bh,bh)
    )@A

    G = A.T@A

    H = 0.5*(H+H.T)
    G = 0.5*(G+G.T)

    return H,G,n


# =====================================================
# 5. Validation
# =====================================================

def validate():

    print("="*75)
    print("G14 OBJECTIVE AND GRADIENT VALIDATION")
    print("="*75)

    rng = np.random.default_rng(2026)

    J = np.array([
        [1.2, 0.1, -0.05],
        [0.2, 0.9, 0.1],
        [-0.1, 0.05, 1.1]
    ])

    b = np.array([
        0.5,-0.3,0.7
    ])

    H,G,n = vqls_matrices(J,b)

    theta = rng.uniform(
        -np.pi,np.pi,
        size=(3,n,3)
    )

    P = theta.size

    print("\nPAULI DECOMPOSITION")

    for label,M in [
        ("H",H),("G",G)
    ]:

        coeff = pauli_decomposition(M)

        reconstructed = sum(
            c*pauli_matrix(w)
            for w,c in coeff.items()
        )

        error = np.linalg.norm(
            reconstructed-M
        )

        assert error < 1e-10

        print(
            label,
            "terms:",len(coeff),
            "error:",error
        )

    configs = [
        ("ideal",0.0,0.0,"depolarizing"),
        ("low_dep",1e-4,1e-3,"depolarizing"),
        ("moderate_dep",1e-3,1e-2,"depolarizing"),
        ("moderate_amp",1e-3,1e-2,"amplitude_damping")
    ]

    for label,p1,p2,model in configs:

        print("\nCONFIGURATION:",label)

        exact = QuantumObjective(
            n=n,
            shots=None,
            seed=11,
            p1=p1,
            p2=p2,
            noise_model=model
        )

        exact.set_matrices(H,G)

        C,f,g = exact.cost(theta)

        grad = exact.gradient(
            theta,f,g
        )

        rho = exact_density(
            theta,n,p1,p2,model
        )

        f_ref = np.trace(H@rho).real
        g_ref = np.trace(G@rho).real

        assert abs(f-f_ref) < 1e-10
        assert abs(g-g_ref) < 1e-10

        # Independent finite-difference
        # gradient validation

        fd = np.zeros_like(theta)

        eps = 1e-6

        for idx in np.ndindex(
            theta.shape
        ):

            plus = theta.copy()
            minus = theta.copy()

            plus[idx] += eps
            minus[idx] -= eps

            Cp = exact.cost(plus)[0]
            Cm = exact.cost(minus)[0]

            fd[idx] = (
                Cp-Cm
            )/(2*eps)

        grad_error = np.linalg.norm(
            grad-fd
        )

        assert grad_error < 1e-6

        print("Exact cost:",C)
        print("Gradient norm:",
              np.linalg.norm(grad))
        print("Gradient FD error:",
              grad_error)

        print("Measurement groups:",
              len(exact.groups))

        print("Analytic validation: PASSED")

        # Finite-shot objective and gradient

        for shots in [
            1024,4096,16384
        ]:

            cost_errors = []
            gradient_errors = []
            gradient_cosines = []

            for seed in [
                11,23,37
            ]:

                obj = QuantumObjective(
                    n=n,
                    shots=shots,
                    seed=seed,
                    p1=p1,
                    p2=p2,
                    noise_model=model
                )

                obj.set_matrices(H,G)

                Cs,fs,gs = obj.cost(
                    theta
                )

                assert np.isfinite(Cs)

                grads = obj.gradient(
                    theta,fs,gs
                )

                assert np.all(
                    np.isfinite(grads)
                )

                cost_errors.append(
                    abs(Cs-C)
                )

                gradient_errors.append(
                    np.linalg.norm(
                        grads-grad
                    )
                )

                denom = (
                    np.linalg.norm(grads)
                    * np.linalg.norm(grad)
                )

                gradient_cosines.append(
                    np.sum(grads*grad)/denom
                    if denom > 0
                    else np.nan
                )

                diag = obj.diagnostics()

                m = len(obj.groups)

                assert (
                    diag["objective_circuits"]
                    == m
                )

                assert (
                    diag["gradient_circuits"]
                    == 2*P*m
                )

                assert (
                    diag["total_shots"]
                    == (1+2*P)*m*shots
                )

            print(
                f"shots={shots:6d} "
                f"cost_error={np.mean(cost_errors):.6e} "
                f"gradient_error={np.mean(gradient_errors):.6e} "
                f"gradient_cosine={np.mean(gradient_cosines):.8f} "
                f"circuits={diag['total_circuits']} "
                f"total_shots={diag['total_shots']}"
            )

    print(
        "\nG14 OBJECTIVE AND GRADIENT VALIDATION PASSED"
    )


if __name__ == "__main__":

    validate()

