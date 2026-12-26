import itertools
import numpy as np
import pennylane as qml

from quantum_noise_g14 import (
    noisy_ansatz, I, X, Y, Z
)

PAULI = {
    "I": I,
    "X": X,
    "Y": Y,
    "Z": Z
}


# =====================================================
# 1. Tensor-product Pauli operator
# =====================================================

def pauli_matrix(word):

    P = np.array([[1.0]], dtype=complex)

    for c in word:
        P = np.kron(P, PAULI[c])

    return P


# =====================================================
# 2. Measurement basis rotations
# =====================================================

def rotate_measurement_basis(basis, wires):

    for c, w in zip(basis, wires):

        if c == "X":

            qml.Hadamard(wires=w)

        elif c == "Y":

            qml.adjoint(qml.S)(wires=w)
            qml.Hadamard(wires=w)

        elif c == "Z":

            pass

        else:

            raise ValueError(
                "Invalid measurement basis"
            )


# =====================================================
# 3. Projection onto probability simplex
# =====================================================

def project_simplex(v):

    v = np.asarray(v, dtype=float)

    u = np.sort(v)[::-1]

    cssv = np.cumsum(u)-1.0

    idx = np.arange(1, len(v)+1)

    active = u-cssv/idx > 0

    k = np.where(active)[0][-1]

    tau = cssv[k]/(k+1)

    return np.maximum(v-tau, 0.0)


# =====================================================
# 4. Physical density matrix projection
# =====================================================

def project_density(rho):

    rho = 0.5*(rho+rho.conj().T)

    eigvals, eigvecs = np.linalg.eigh(rho)

    projected = project_simplex(eigvals)

    result = (
        eigvecs
        @ np.diag(projected)
        @ eigvecs.conj().T
    )

    return 0.5*(
        result+result.conj().T
    )


# =====================================================
# 5. Real direction extraction
# =====================================================

def real_direction(rho):

    R = np.asarray(rho.real)

    R = 0.5*(R+R.T)

    eigvals, eigvecs = np.linalg.eigh(R)

    u = eigvecs[:, -1]

    u = u/np.linalg.norm(u)

    # Deterministic sign convention

    j = np.argmax(np.abs(u))

    if u[j] < 0:
        u = -u

    return u, float(eigvals[-1])


# =====================================================
# 6. Finite-shot tomography
# =====================================================

class FiniteShotTomography:

    def __init__(
        self,
        n,
        shots,
        seed=11,
        p1=0.0,
        p2=0.0,
        noise_model="depolarizing"
    ):

        self.n = int(n)
        self.D = 2**self.n

        self.shots = int(shots)

        if self.shots <= 0:
            raise ValueError("Invalid shots")

        self.wires = list(range(self.n))

        self.p1 = p1
        self.p2 = p2
        self.noise_model = noise_model

        self.settings = list(
            itertools.product(
                "XYZ", repeat=self.n
            )
        )

        self.words = list(
            itertools.product(
                "IXYZ", repeat=self.n
            )
        )

        self.matrices = {
            word: pauli_matrix(word)
            for word in self.words
        }

        self.circuit_calls = 0
        self.total_shots = 0

        self.dev = qml.device(
            "default.mixed",
            wires=self.n,
            seed=seed
        )

        @qml.qnode(self.dev)
        def measurement(theta, basis):

            noisy_ansatz(
                theta,
                self.wires,
                p1=self.p1,
                p2=self.p2,
                noise_model=self.noise_model
            )

            rotate_measurement_basis(
                basis, self.wires
            )

            return qml.sample(
                wires=self.wires
            )

        self.measurement = qml.set_shots(
            measurement,
            shots=self.shots
        )

    def reconstruct(self, theta):

        sums = {
            word: 0.0
            for word in self.words
        }

        counts = {
            word: 0
            for word in self.words
        }

        identity = tuple("I"*self.n)

        for basis in self.settings:

            samples = np.asarray(
                self.measurement(
                    theta, basis
                )
            )

            samples = samples.reshape(
                self.shots, self.n
            )

            self.circuit_calls += 1
            self.total_shots += self.shots

            # Convert bit outcomes to +/-1

            signs = (
                1.0-2.0*samples.astype(float)
            )

            # Extract every compatible Pauli word

            for mask in itertools.product(
                [0,1], repeat=self.n
            ):

                if not any(mask):
                    continue

                word = tuple(
                    basis[i] if mask[i] else "I"
                    for i in range(self.n)
                )

                active = [
                    i for i in range(self.n)
                    if mask[i]
                ]

                estimate = np.prod(
                    signs[:,active],
                    axis=1
                ).mean()

                sums[word] += float(estimate)
                counts[word] += 1

        expectations = {
            identity: 1.0
        }

        for word in self.words:

            if word == identity:
                continue

            assert counts[word] > 0

            expectations[word] = (
                sums[word]/counts[word]
            )

        rho_raw = np.zeros(
            (self.D,self.D),
            dtype=complex
        )

        for word,value in expectations.items():

            rho_raw += (
                value*self.matrices[word]
            )

        rho_raw /= self.D

        rho_raw = 0.5*(
            rho_raw+rho_raw.conj().T
        )

        rho = project_density(rho_raw)

        return rho, rho_raw, expectations

    def direction(self, theta):

        rho, rho_raw, expectations = (
            self.reconstruct(theta)
        )

        u, leading = real_direction(rho)

        return u, leading, rho


# =====================================================
# 7. Independent exact reference
#    Used ONLY for validation
# =====================================================

def exact_density(
    theta,
    n,
    p1,
    p2,
    noise_model
):

    wires = list(range(n))

    dev = qml.device(
        "default.mixed",
        wires=n
    )

    @qml.qnode(dev)
    def circuit():

        noisy_ansatz(
            theta,
            wires,
            p1=p1,
            p2=p2,
            noise_model=noise_model
        )

        return qml.density_matrix(
            wires=wires
        )

    return np.asarray(circuit())


# =====================================================
# 8. Validation
# =====================================================

def validate():

    print("="*75)
    print("G14 FINITE-SHOT TOMOGRAPHY VALIDATION")
    print("="*75)

    n = 2
    layers = 3

    rng = np.random.default_rng(2026)

    theta = rng.uniform(
        -np.pi,
        np.pi,
        size=(layers,n,3)
    )

    seeds = [11,23,37]

    shot_levels = [
        1024,4096,16384
    ]

    configs = [
        ("ideal",0.0,0.0,"depolarizing"),
        ("low_dep",1e-4,1e-3,"depolarizing"),
        ("moderate_dep",1e-3,1e-2,"depolarizing"),
        ("moderate_amp",1e-3,1e-2,"amplitude_damping")
    ]

    # Validate all measurement bases using
    # deterministic Pauli eigenstates.

    print("\nMEASUREMENT BASIS VALIDATION")

    for c in "XYZ":

        dev = qml.device(
            "default.qubit",
            wires=1,
            seed=11
        )

        @qml.qnode(dev)
        def basis_test():

            if c == "X":

                qml.Hadamard(wires=0)

            elif c == "Y":

                qml.Hadamard(wires=0)
                qml.S(wires=0)

            rotate_measurement_basis(
                [c],[0]
            )

            return qml.sample(wires=[0])

        test = qml.set_shots(
            basis_test,
            shots=1024
        )

        samples = np.asarray(test())

        assert np.all(samples == 0)

        print(f"Basis {c}: PASSED")

    print("\nTOMOGRAPHY ACCURACY")

    for label,p1,p2,model in configs:

        rho_exact = exact_density(
            theta,n,p1,p2,model
        )

        u_exact,_ = real_direction(
            rho_exact
        )

        exact_pauli = {
            word: np.trace(
                rho_exact@pauli_matrix(word)
            ).real
            for word in itertools.product(
                "IXYZ",repeat=n
            )
        }

        for shots in shot_levels:

            frob_errors = []
            raw_errors = []
            overlaps = []
            pauli_errors = []
            negative_eigenvalues = []

            for seed in seeds:

                tomo = FiniteShotTomography(
                    n=n,
                    shots=shots,
                    seed=seed,
                    p1=p1,
                    p2=p2,
                    noise_model=model
                )

                rho,rho_raw,est = (
                    tomo.reconstruct(theta)
                )

                u,_ = real_direction(rho)

                eig = np.linalg.eigvalsh(rho)

                assert abs(
                    np.trace(rho)-1
                ) < 1e-10

                assert eig.min() > -1e-10

                assert abs(
                    np.linalg.norm(u)-1
                ) < 1e-10

                assert tomo.circuit_calls == 9

                assert tomo.total_shots == (
                    9*shots
                )

                frob_errors.append(
                    np.linalg.norm(
                        rho-rho_exact
                    )
                )

                raw_errors.append(
                    np.linalg.norm(
                        rho_raw-rho_exact
                    )
                )

                overlaps.append(
                    abs(u@u_exact)**2
                )

                pauli_errors.append(
                    np.sqrt(np.mean([
                        (est[word]-value)**2
                        for word,value
                        in exact_pauli.items()
                    ]))
                )

                negative_eigenvalues.append(
                    np.linalg.eigvalsh(
                        rho_raw
                    ).min()
                )

            print(
                f"{label:16s} "
                f"shots={shots:6d} "
                f"raw_error={np.mean(raw_errors):.6e} "
                f"rho_error={np.mean(frob_errors):.6e} "
                f"direction_overlap={np.mean(overlaps):.8f} "
                f"pauli_rmse={np.mean(pauli_errors):.6e} "
                f"raw_min_eig={min(negative_eigenvalues):.6e} "
                f"readout_circuits=9 "
                f"total_shots={9*shots}"
            )

    print(
        "\nG14 TOMOGRAPHY VALIDATION PASSED"
    )


if __name__ == "__main__":

    validate()

