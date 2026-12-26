import sys
import json
import subprocess

from pathlib import Path

rows = [
    json.loads(line)
    for line in
    Path(sys.argv[1]).read_text().splitlines()
    if line.strip()
]

i = int(sys.argv[2])

assert 0 <= i < len(rows)

command = [
    sys.executable,
    "-u",
    "run_g15.py"
]

for key,value in rows[i].items():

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

