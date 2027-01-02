#!/usr/bin/env bash
# Run from any directory with the three scanners on PATH. Never install the project.
set -eu
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
status=0
gitleaks git --redact=100 --log-opts="--all" . || status=1
gitleaks git --redact=100 --pre-commit --staged . || status=1
semgrep scan --metrics=off --disable-version-check --config p/python --severity ERROR --strict --error . || status=1

# Pass only exact public package pins to pip-audit. Do not install arbitrary PR dependencies.
python3 -I - "$work/pins.txt" <<'PY'
import pathlib
import re
import sys
import tomllib

project = tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]
requirements = list(project["dependencies"])
for group in project.get("optional-dependencies", {}).values():
    requirements.extend(group)
pins = []
for requirement in requirements:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+(?:(?:==|>=)[0-9]+(?:\.[0-9]+)*)?", requirement):
        raise SystemExit(f"Review unsupported dependency format: {requirement!r}")
    if "==" in requirement:
        pins.append(requirement)
    else:
        print("Unpinned requirement excluded from pin audit:", requirement)
if not pins:
    raise SystemExit("No exact versions to audit")
pathlib.Path(sys.argv[1]).write_text("\n".join(pins) + "\n")
PY
pip-audit --disable-pip --no-deps --progress-spinner off -r "$work/pins.txt" || status=1
exit "$status"
