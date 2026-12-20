"""Optional single authenticated Inkling proposal. The model supplies data only."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions"
PROMPT = """Design a finite example of delayed causal influence for a tied rank-one
component in a three-pass loop. Start x=[1,1,1,1]. Each pass applies the SAME
left rotation x'=[x1,x2,x3,x0]. Component c (zero-based) reads input x[c]
and writes just that scalar to output index (c-1) mod 4. In one arm delete
component target on pass 0 only (write zero instead), in another delete
a different component sham on pass 0 only. All later passes are intact.
Choose a fixed integer readout w with four entries in [-3,3]. The margin
is w dot state. Require a positive clean margin. Immediately after the first
pass BOTH edited margins must equal the clean margin. After the third pass
the target margin must be strictly negative, sham strictly positive.
Return only JSON with keys target, sham, w, clean, edited, control.
The last three are each arrays of three integer margins after passes 0,1,2.
This is for an integer witness. No code or prose."""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def request(prompt):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "reasoning_effort": "low",
        "max_completion_tokens": 8192,
    }
    auth = json.dumps("Authorization: Bearer " + os.environ["TINKER_API_KEY"])
    response = subprocess.run(
        [
            "curl",
            "--disable",
            "--fail",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--max-time",
            "90",
            "--max-filesize",
            "262144",
            "--header",
            "Content-Type: application/json",
            "--data-binary",
            json.dumps(payload),
            "--config",
            "-",
            URL,
        ],
        input=("header = " + auth + "\n").encode(),
        capture_output=True,
        timeout=95,
    )
    if response.returncode:
        raise RuntimeError(
            f"Inkling request failed (curl {response.returncode}) " + response.stderr.decode()[:120]
        )
    body = json.loads(response.stdout)
    choice = body["choices"][0]
    if body["model"] != MODEL or choice["finish_reason"] != "stop":
        raise ValueError(f"incomplete response ({choice['finish_reason']}) or model mismatch")
    answer = json.loads(
        choice["message"]["content"].strip().removeprefix("```json").removesuffix("```")
    )
    return {
        "model": MODEL,
        "prompt_sha256": digest(prompt.encode()),
        "response_sha256": digest(response.stdout),
        "usage": {key: int(body["usage"][key]) for key in ("prompt_tokens", "completion_tokens")},
        "candidate": answer,
    }


def capture(destination):
    receipt = request(PROMPT)
    answer = receipt["candidate"]
    if set(answer) != {"target", "sham", "w", "clean", "edited", "control"}:
        raise ValueError("unexpected candidate keys")
    for key, value in answer.items():
        size = {"w": 4, "target": 0, "sham": 0}.get(key, 3)
        vals = value if size else [value]
        if (
            type(vals) is not list
            or len(vals) != (size or 1)
            or any(type(v) is not int or abs(v) > 100 for v in vals)
        ):
            raise ValueError("expected small integer candidate")
    with destination.open("x") as out:
        print(json.dumps(receipt, indent=2), file=out)


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
