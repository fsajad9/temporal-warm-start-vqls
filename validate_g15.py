import numpy as np

from run_custom_g89 import (
    rhs as rhs_g9,
    jac as jac_g9,
    initial as initial_g9
)

from run_g15 import (
    FisherKPP,
    make_system,
    solve_linear
)

rng = np.random.default_rng(2026)

print("="*75)
print("G15 MODEL VALIDATION")
print("="*75)

for d in [4,8,16,32,64]:

    model = FisherKPP(d)

    name = f"rd{d}"

    y0 = model.initial()

    assert np.allclose(
        y0,initial_g9(name),
        rtol=1e-13,atol=1e-14
    )

    for test in range(5):

        y = y0+0.1*rng.normal(size=d)

        f = model.rhs(y)

        J = model.jac(y).toarray()

        assert np.allclose(
            f,rhs_g9(name,y),
            rtol=1e-12,atol=1e-12
        )

        assert np.allclose(
            J,jac_g9(name,y),
            rtol=1e-12,atol=1e-12
        )

        for n in [1,2]:

            yp = y0

            ym = y0+0.01

            F,Jfun = make_system(
                model,n,0.02,yp,ym
            )

            if n == 1:

                refF = (
                    y-yp
                    -0.02*rhs_g9(name,y)
                )

                refJ = (
                    np.eye(d)
                    -0.02*jac_g9(name,y)
                )

            else:

                refF = (
                    3*y-4*yp+ym
                    -0.04*rhs_g9(name,y)
                )

                refJ = (
                    3*np.eye(d)
                    -0.04*jac_g9(name,y)
                )

            assert np.allclose(
                F(y),refF,
                rtol=1e-12,atol=1e-12
            )

            assert np.allclose(
                Jfun(y).toarray(),refJ,
                rtol=1e-12,atol=1e-12
            )

    print(
        f"Dimension {d}:",
        "initial/RHS/Jacobian/BDF PASSED"
    )

# Check residual-first acceptance and GMRES
# against a known linear system.

model = FisherKPP(8)

J = (
    model.I
    -0.02*model.jac(model.initial())
).tocsr()

exact = rng.normal(size=8)

b = J@exact

for eta in [0.5,0.9]:

    for method,source in [
        ("direct",None),
        ("gmres_zero",None),
        ("gmres_sequential",exact),
        ("gmres_temporal",exact)
    ]:

        delta,m = solve_linear(
            J,b,eta,method,
            source,30,100
        )

        assert m["accepted"]

        assert m["fallbacks"] == 0

        assert np.linalg.norm(
            J@delta-b
        )/np.linalg.norm(b) <= eta

        if source is not None:

            assert m["immediate_acceptance"] == 1

            assert m["gmres_iterations"] == 0

            assert m["gmres_matvecs"] == 0

        print(
            method,
            "eta=",eta,
            "PASSED"
        )

print("G15 VALIDATION PASSED")

