import json
import subprocess
import sys
import os
from pathlib import Path

manifest = Path(sys.argv[1])
index = int(sys.argv[2])

with manifest.open() as f:
    jobs = [json.loads(line) for line in f]

j = jobs[index]

tag = (
    f"{j['model']}_{j['scheme']}"
    f"_alpha{j['alpha']:g}"
    f"_h{j['h']:g}"
    f"_N{j['N']}"
    f"_p{j['noise']:g}"
    f"_{j['name']}"
    f"_seed{j['seed']}"
)

out = Path("results_g89") / tag
out.mkdir(parents=True,exist_ok=True)

done = out / "DONE"

if done.exists():
    print("Already completed:",tag)
    sys.exit(0)

with (out/"config.json").open("w") as f:
    json.dump(j,f,indent=2)

cmd = [
    sys.executable,
    "-u",
    "run_custom_g89.py",

    "--model",j["model"],
    "--scheme",j["scheme"],
    "--method",j["method"],

    "--h",str(j["h"]),
    "--T",str(j["T"]),
    "--alpha",str(j["alpha"]),

    "--seed",str(j["seed"]),
    "--noise",str(j["noise"]),
    "--layers",str(j["layers"]),

    "--fixed-eta",str(j["fixed_eta"]),
    "--eta-min",str(j["eta_min"]),
    "--eta-max",str(j["eta_max"]),
    "--eta-c",str(j["eta_c"]),
    "--eta-gamma",str(j["eta_gamma"]),

    "--cost-exploration",str(j["exploration"]),
    "--cost-arms",
    "0.1","0.2","0.3","0.4","0.5",
    "0.6","0.7","0.8","0.9",

    "--custom-lr","0.03",
    "--custom-budget","10000",

    "--newton-tol","1e-9",
    "--newton-maxiter","200",

    "--max-restarts","20",
    "--max-step-retries","3",

    "--progress","50",
    "--checkpoint","50",
    "--transient","0",

    "--out",str(out)
]

print("="*60,flush=True)
print(json.dumps(j,indent=2),flush=True)
print("="*60,flush=True)

with (out/"command.json").open("w") as f:
    json.dump(cmd,f,indent=2)

result = subprocess.run(cmd)

summaries = list(out.glob("*/summary.json"))

success = False

for path in summaries:

    with path.open() as f:
        s = json.load(f)

    if (
        s.get("success",0) == 1
        and s.get("steps_completed",0) == j["N"]
    ):
        success = True
        break

status = dict(
    returncode=result.returncode,
    success=success,
    expected_steps=j["N"]
)

with (out/"job_status.json").open("w") as f:
    json.dump(status,f,indent=2)

if success and result.returncode == 0:

    done.write_text("SUCCESS\n")
    print("COMPLETED:",tag,flush=True)

else:

    print("FAILED OR INCOMPLETE:",tag,flush=True)
    sys.exit(1)
