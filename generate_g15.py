import ast
import json
import itertools

from pathlib import Path

# Recover Newton defaults directly from G9,
# instead of guessing them.

tree = ast.parse(
    Path("run_custom_g89.py").read_text()
)

defaults = {}

for node in ast.walk(tree):

    if not isinstance(node,ast.Call):

        continue

    if not isinstance(
        node.func,ast.Attribute
    ):

        continue

    if node.func.attr != "add_argument":

        continue

    if not node.args:

        continue

    arg = node.args[0]

    if not isinstance(arg,ast.Constant):

        continue

    if not isinstance(arg.value,str):

        continue

    for kw in node.keywords:

        if kw.arg == "default":

            try:

                defaults[arg.value] = (
                    ast.literal_eval(kw.value)
                )

            except (
                ValueError,TypeError
            ):

                pass

required = [
    "--newton-tol",
    "--newton-maxiter",
    "--max-step-retries"
]

for key in required:

    if key not in defaults:

        raise RuntimeError(
            f"Cannot recover G9 default: {key}"
        )

print("G9 Newton defaults:")

for key in required:

    print(key,defaults[key])

dims = [
    4,8,16,32,64,
    128,256,512,1024
]

base = {
    "h":0.02,
    "T":2.0,
    "newton_tol":
        defaults["--newton-tol"],
    "newton_maxiter":
        defaults["--newton-maxiter"],
    "max_step_retries":
        defaults["--max-step-retries"],
    "restart":30,
    "max_cycles":100,
    "out":"results_g15"
}

rows = []

for d in dims:

    rows.append({
        **base,
        "dim":d,
        "method":"direct",
        "eta":0.9
    })

for d,eta,method in itertools.product(
    dims,
    [0.5,0.9],
    [
        "gmres_zero",
        "gmres_sequential",
        "gmres_temporal"
    ]
):

    rows.append({
        **base,
        "dim":d,
        "eta":eta,
        "method":method
    })

assert len(rows) == 63

out = Path("manifests_g15")

out.mkdir(exist_ok=True)

path = out/"G15.jsonl"

with path.open("w") as file:

    for row in rows:

        file.write(
            json.dumps(row)+"\n"
        )

print("="*75)
print("G15 MANIFEST")
print("="*75)
print("Direct jobs:",9)
print("GMRES jobs:",54)
print("Total jobs:",len(rows))
print("Manifest:",path)
print("G15 MANIFEST PASSED")

