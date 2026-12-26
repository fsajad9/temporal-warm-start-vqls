import sys
import json
import subprocess

from pathlib import Path

manifest = Path(sys.argv[1])

task_id = int(sys.argv[2])

rows = [
    json.loads(line)
    for line
    in manifest.read_text().splitlines()
    if line.strip()
]

assert 0 <= task_id < len(rows)

command = [
    sys.executable,
    "-u",
    "run_e2e_g14.py"
]

for key,value in rows[task_id].items():

    command.extend([
        "--"+key.replace("_","-"),
        str(value)
    ])

print(
    "COMMAND:",
    " ".join(command),
    flush=True
)

subprocess.run(
    command,
    check=True
)

