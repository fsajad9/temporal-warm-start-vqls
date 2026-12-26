import json
import itertools

from pathlib import Path

out = Path("manifests_g14")

out.mkdir(exist_ok=True)

rows = []

for benchmark,eta,shots in itertools.product(
    [
        "stiff_BDF2",
        "financial_BDF2",
        "financial_GL"
    ],
    [0.5,0.9],
    [1024,16384]
):

    rows.append({
        "benchmark":benchmark,
        "eta":eta,
        "seed":11,
        "shots":shots,
        "p1":0.001,
        "p2":0.01,
        "noise_model":"depolarizing",
        "layers":3,
        "lr":0.03,
        "max_updates":100,
        "max_restarts":2,
        "pilot":1,
        "out":"results_g14_pilot"
    })

path = out/"G14_pilot.jsonl"

with path.open("w") as f:

    for row in rows:

        f.write(
            json.dumps(row)+"\n"
        )

print("Pilot jobs:",len(rows))
print("Manifest:",path)

assert len(rows) == 12

