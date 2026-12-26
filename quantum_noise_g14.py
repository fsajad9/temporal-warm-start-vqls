import numpy as np
import pennylane as qml

# =====================================================
# 1. Pauli matrices
# =====================================================

I = np.eye(2, dtype=complex)

X = np.array([
    [0, 1],
    [1, 0]
], dtype=complex)

Y = np.array([
    [0, -1j],
    [1j, 0]
], dtype=complex)

Z = np.diag([1, -1]).astype(complex)

PAULIS = [I, X, Y, Z]


# =====================================================
# 2. Two-qubit depolarizing channel
# =====================================================

def two_qubit_kraus(p):

    if not 0 <= p <= 1:
        raise ValueError("Invalid noise probability")

    kraus = [
        np.sqrt(1-p)*np.eye(4, dtype=complex)
    ]

    for i, A in enumerate(PAULIS):

        for j, B in enumerate(PAULIS):

            if i == 0 and j == 0:
                continue

            kraus.append(
                np.sqrt(p/15)*np.kron(A, B)
            )

    return kraus


# =====================================================
# 3. Gate-level noisy ansatz
# =====================================================

def noisy_ansatz(
    theta,
    wires,
    p1=0.0,
    p2=0.0,
    noise_model="depolarizing"
):

    wires = list(wires)

    n = len(wires)
    layers = theta.shape[0]

    if theta.shape != (layers, n, 3):
        raise ValueError("Invalid parameter shape")

    if not (0 <= p1 <= 1 and 0 <= p2 <= 1):
        raise ValueError("Invalid noise probability")

    if noise_model not in [
        "depolarizing",
        "amplitude_damping"
    ]:
        raise ValueError("Unknown noise model")

    kraus = (
        two_qubit_kraus(p2)
        if p2 > 0 and noise_model == "depolarizing"
        else None
    )

    for layer in range(layers):

        # Single-qubit rotations

        for i, wire in enumerate(wires):

            qml.Rot(
                theta[layer, i, 0],
                theta[layer, i, 1],
                theta[layer, i, 2],
                wires=wire
            )

            if p1 > 0:

                if noise_model == "depolarizing":

                    qml.DepolarizingChannel(
                        p1, wires=wire
                    )

                else:

                    qml.AmplitudeDamping(
                        p1, wires=wire
                    )

        # Entangling gates

        if n > 1:

            r = layer % (n-1) + 1

            for i in range(n):

                control = wires[i]
                target = wires[(i+r) % n]

                qml.CNOT(
                    wires=[control, target]
                )

                if p2 > 0:

                    if noise_model == "depolarizing":

                        qml.QubitChannel(
                            kraus,
                            wires=[control, target]
                        )

                    else:

                        qml.AmplitudeDamping(
                            p2, wires=control
                        )

                        qml.AmplitudeDamping(
                            p2, wires=target
                        )


# =====================================================
# 4. Gate counting
# =====================================================

def gate_counts(n, layers):

    return {
        "single_qubit_rotations": n*layers,
        "two_qubit_cnots": (
            n*layers if n > 1 else 0
        )
    }


# =====================================================
# 5. Validation
# =====================================================

def validate():

    print("="*75)
    print("G14 GATE-LEVEL NOISE VALIDATION")
    print("="*75)

    rng = np.random.default_rng(2026)

    max_equivalence_error = 0.0

    for n in [1, 2, 3]:

        for layers in [1, 3, 5]:

            wires = list(range(n))

            dev = qml.device(
                "default.mixed",
                wires=n
            )

            @qml.qnode(dev)
            def original(theta):

                qml.StronglyEntanglingLayers(
                    theta,
                    wires=wires
                )

                return qml.density_matrix(
                    wires=wires
                )

            @qml.qnode(dev)
            def modified(theta):

                noisy_ansatz(
                    theta,
                    wires,
                    p1=0.0,
                    p2=0.0
                )

                return qml.density_matrix(
                    wires=wires
                )

            for trial in range(3):

                theta = rng.uniform(
                    -np.pi,
                    np.pi,
                    size=(layers,n,3)
                )

                rho1 = np.asarray(
                    original(theta)
                )

                rho2 = np.asarray(
                    modified(theta)
                )

                err = np.linalg.norm(
                    rho1-rho2
                )

                max_equivalence_error = max(
                    max_equivalence_error,
                    err
                )

                assert err < 1e-10, (
                    n,layers,trial,err
                )

            print(
                f"Equivalence: n={n}, "
                f"layers={layers}: PASSED"
            )

    print(
        "\nMaximum noiseless equivalence error:",
        max_equivalence_error
    )

    print("\nKRAUS VALIDATION")

    for p in [0.0, 0.001, 0.01, 0.1]:

        K = two_qubit_kraus(p)

        check = sum(
            k.conj().T @ k for k in K
        )

        err = np.linalg.norm(
            check-np.eye(4)
        )

        assert err < 1e-12

        print(
            f"p={p:g}, "
            f"trace preservation error={err:.4e}"
        )

    print("\nNOISY STATE VALIDATION")

    n = 2
    layers = 3
    wires = list(range(n))

    theta = rng.uniform(
        -np.pi,
        np.pi,
        size=(layers,n,3)
    )

    dev = qml.device(
        "default.mixed",
        wires=n
    )

    @qml.qnode(dev)
    def circuit(theta, p1, p2, model):

        noisy_ansatz(
            theta,
            wires,
            p1=p1,
            p2=p2,
            noise_model=model
        )

        return qml.density_matrix(
            wires=wires
        )

    rho_ref = np.asarray(
        circuit(
            theta,0.0,0.0,
            "depolarizing"
        )
    )

    for model in [
        "depolarizing",
        "amplitude_damping"
    ]:

        for p1,p2 in [
            (0.0,0.0),
            (1e-4,1e-3),
            (1e-3,1e-2),
            (1e-2,5e-2)
        ]:

            rho = np.asarray(
                circuit(
                    theta,p1,p2,model
                )
            )

            eig = np.linalg.eigvalsh(rho)

            trace = np.trace(rho).real

            purity = np.trace(
                rho @ rho
            ).real

            fidelity = np.trace(
                rho_ref @ rho
            ).real

            assert abs(trace-1) < 1e-10

            assert eig.min() > -1e-10

            assert purity <= 1+1e-10

            assert fidelity >= -1e-10

            assert fidelity <= 1+1e-10

            print(
                f"{model:20s} "
                f"p1={p1:.4g} "
                f"p2={p2:.4g} "
                f"trace={trace:.8f} "
                f"purity={purity:.8f} "
                f"fidelity={fidelity:.8f}"
            )

    print("\nGATE COUNTS")

    print(gate_counts(2,3))

    print("\nG14 NOISE MODULE VALIDATION PASSED")


if __name__ == "__main__":

    validate()

