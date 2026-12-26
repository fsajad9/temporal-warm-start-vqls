import numpy as np
from pathlib import Path
from scipy.integrate import solve_ivp

Y0 = np.array([2., -1., 1.])

def rhs(u):
    x, y, z = u
    return np.array([
        z + (y-1)*x,
        1-0.1*y-x*x,
        -x-z
    ])

def jac(u):
    x, y, z = u
    return np.array([
        [y-1, x, 1],
        [-2*x, -0.1, 0],
        [-1, 0, -1]
    ])

configs = [
    ("BDF1", 20),
    ("BDF2", 3),
    ("BDF2", 20),
    ("BDF2", 100)
]

h = 0.02
I = np.eye(3)

for scheme, N in configs:

    T = N*h
    t = np.linspace(0, T, N+1)
    Y = np.zeros((N+1, 3))
    Y[0] = Y0

    max_residual = 0.0

    for n in range(1, N+1):

        z = Y[n-1].copy()

        for k in range(51):

            if scheme == "BDF1" or n == 1:
                F = z-Y[n-1]-h*rhs(z)
                J = I-h*jac(z)
            else:
                F = (
                    3*z-4*Y[n-1]+Y[n-2]
                    -2*h*rhs(z)
                )
                J = 3*I-2*h*jac(z)

            residual = np.linalg.norm(F)

            if residual <= 1e-13:
                break

            if k == 50:
                raise RuntimeError(
                    f"Newton failed: {scheme}, N={N}, n={n}"
                )

            z += np.linalg.solve(J, -F)

        Y[n] = z
        max_residual = max(max_residual, residual)

    ref = solve_ivp(
        lambda t, y: rhs(y),
        (0, T),
        Y0,
        method="DOP853",
        rtol=3e-14,
        atol=3e-15,
        t_eval=t
    )

    if not ref.success:
        raise RuntimeError(ref.message)

    folder = Path(
        f"results_v4/financial_{scheme}_alpha1"
        f"_h0.02_N{N}_p0_CLASSICAL_seed11"
    )

    folder.mkdir(parents=True, exist_ok=True)

    if list(folder.rglob("trajectory.npz")):
        raise RuntimeError(
            f"Existing trajectory found: {folder}"
        )

    np.savez_compressed(
        folder/"trajectory.npz",
        time=t,
        states=Y
    )

    np.savez_compressed(
        folder/"reference_DOP853.npz",
        time=t,
        states=ref.y.T
    )

    E_disc = np.max(
        np.linalg.norm(Y-ref.y.T, axis=1)
    )

    print(
        f"{scheme} N={N:3d} T={T:.2f} "
        f"residual={max_residual:.4e} "
        f"E_disc={E_disc:.4e}"
    )

print("\nAll missing classical references generated.")
