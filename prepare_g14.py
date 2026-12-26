import json
import numpy as np
from pathlib import Path

ROOT = Path("results_g12")
OUT = Path("manifests_g14")

OUT.mkdir(exist_ok=True)

BENCHMARKS = [
    "stiff_BDF2",
    "financial_BDF2",
    "financial_GL"
]

STEPS = np.rint(
    np.linspace(2,200,10)
).astype(int)

ITERATIONS = [0,1]

print("="*75)
print("G14 CONTROLLED SYSTEM PREPARATION")
print("="*75)

print("Selected steps:",STEPS.tolist())
print("Selected iterations:",ITERATIONS)

report = []

for benchmark in BENCHMARKS:

    print("\nBENCHMARK:",benchmark)

    files = sorted(
        ROOT.glob(
            f"{benchmark}_*/reference_systems.npz"
        )
    )

    assert len(files) == 10, (
        benchmark,len(files)
    )

    with np.load(
        files[0],allow_pickle=False
    ) as data:

        ref = {
            key:data[key].copy()
            for key in data.files
        }

    # Verify independence from eta and seed

    max_difference = 0.0

    for file in files[1:]:

        with np.load(
            file,allow_pickle=False
        ) as data:

            for key in [
                "J","b","states",
                "exact_direction"
            ]:

                assert (
                    ref[key].shape
                    == data[key].shape
                )

                difference = float(
                    np.max(
                        np.abs(
                            ref[key]-data[key]
                        )
                    )
                )

                max_difference = max(
                    max_difference,difference
                )

                assert np.allclose(
                    ref[key],data[key],
                    rtol=1e-12,
                    atol=1e-14
                ), (benchmark,file,key)

            for key in [
                "step","newton_iter"
            ]:

                assert np.array_equal(
                    ref[key],data[key]
                )

    print(
        "Reference consistency:",
        "PASSED"
    )

    print(
        "Maximum difference:",
        max_difference
    )

    J = ref["J"]
    b = ref["b"]

    step = ref["step"]
    iteration = ref["newton_iter"]

    direction = ref["exact_direction"]

    assert np.all(np.isfinite(J))
    assert np.all(np.isfinite(b))

    keys = [
        (int(n),int(k))
        for n,k in zip(step,iteration)
    ]

    index = {
        key:i
        for i,key in enumerate(keys)
    }

    assert len(index) == len(keys)

    assert keys == sorted(keys)

    targets = []
    sources = set()

    missing = []

    for n in STEPS:

        for k in ITERATIONS:

            key = (int(n),int(k))

            if key not in index:

                missing.append(key)
                continue

            target = index[key]

            matched_key = (
                int(n)-1,int(k)
            )

            matched = index.get(
                matched_key,-1
            )

            sequential = target-1

            if (
                matched < 0
                or sequential < 0
            ):

                missing.append(key)
                continue

            sources.add(matched)
            sources.add(sequential)

            assert matched < target
            assert sequential < target

            def similarity(i,j):

                bi = b[i]
                bj = b[j]

                denominator = (
                    np.linalg.norm(bi)
                    *np.linalg.norm(bj)
                )

                assert denominator > 0

                return float(
                    abs(bi@bj)/denominator
                )

            targets.append({
                "target_id":int(target),
                "step":int(n),
                "newton_iter":int(k),

                "matched_source":
                    int(matched),

                "sequential_source":
                    int(sequential),

                "condition_number":
                    float(
                        np.linalg.cond(
                            J[target]
                        )
                    ),

                "rhs_norm":
                    float(
                        np.linalg.norm(
                            b[target]
                        )
                    ),

                "matched_rhs_similarity":
                    similarity(
                        target,matched
                    ),

                "sequential_rhs_similarity":
                    similarity(
                        target,sequential
                    ),

                "matched_direction_similarity":
                    float(
                        abs(
                            direction[target]
                            @direction[matched]
                        )**2
                    ),

                "sequential_direction_similarity":
                    float(
                        abs(
                            direction[target]
                            @direction[sequential]
                        )**2
                    )
            })

    required = sorted(
        sources.union(
            row["target_id"]
            for row in targets
        )
    )

    assert len(targets) > 0

    for i in required:

        assert np.linalg.norm(b[i]) > 0

        cond = np.linalg.cond(J[i])

        assert np.isfinite(cond)

        assert np.linalg.matrix_rank(
            J[i]
        ) == J[i].shape[0]

    np.savez_compressed(
        OUT/f"{benchmark}_systems.npz",
        J=J,
        b=b,
        step=step,
        newton_iter=iteration,
        exact_direction=direction
    )

    selection = {
        "benchmark":benchmark,

        "reference_file":
            str(files[0]),

        "targets":targets,

        "source_ids":
            sorted(sources),

        "required_ids":required,

        "missing_targets":missing
    }

    with open(
        OUT/f"{benchmark}_selection.json",
        "w"
    ) as f:

        json.dump(
            selection,f,indent=2
        )

    summary = {
        "benchmark":benchmark,

        "reference_files":
            len(files),

        "reference_systems":
            len(J),

        "selected_targets":
            len(targets),

        "unique_sources":
            len(sources),

        "unique_required_systems":
            len(required),

        "missing_targets":
            len(missing),

        "max_reference_difference":
            max_difference,

        "mean_matched_rhs_similarity":
            float(np.mean([
                row["matched_rhs_similarity"]
                for row in targets
            ])),

        "mean_sequential_rhs_similarity":
            float(np.mean([
                row["sequential_rhs_similarity"]
                for row in targets
            ])),

        "mean_matched_direction_similarity":
            float(np.mean([
                row["matched_direction_similarity"]
                for row in targets
            ])),

        "mean_sequential_direction_similarity":
            float(np.mean([
                row["sequential_direction_similarity"]
                for row in targets
            ])),

        "max_condition_number":
            max(
                row["condition_number"]
                for row in targets
            )
    }

    report.append(summary)

    print(
        json.dumps(
            summary,indent=2
        )
    )

    if missing:

        print(
            "WARNING: Missing targets:",
            missing
        )

with open(
    OUT/"selection_report.json","w"
) as f:

    json.dump(
        report,f,indent=2
    )

total_targets = sum(
    r["selected_targets"]
    for r in report
)

total_sources = sum(
    r["unique_sources"]
    for r in report
)

factor = 2*11*5

print("\nEXPERIMENT SIZE")

print(
    "Selected distinct targets:",
    total_targets
)

print(
    "Unique source systems:",
    total_sources
)

print(
    "Planned jobs:",
    len(BENCHMARKS)*factor
)

print(
    "Planned target solves:",
    total_targets*factor*3
)

print(
    "Planned source solves:",
    total_sources*factor
)

print(
    "Planned total solves:",
    factor*(
        total_targets*3
        +total_sources
    )
)

print(
    "\nG14 SYSTEM PREPARATION PASSED"
)

