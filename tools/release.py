"""Qualify a clean checkout and its wheel pair through Bazel. See docs/guides/tools/wheels.md."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wheels  # noqa: E402

QUERY = r'attr(tags, "\brelease\b", kind(".*_test rule", //...))'
GATE = "--config=gate"


def bazel(*args: str) -> None:
    print("bazel", *args, flush=True)
    subprocess.run(["bazel", *args], check=True)


def selected() -> dict[str, list[str]]:
    """Group CPU verdicts by their shared device action. A standalone test owns its own action."""
    # The tag query includes manual sanitizer and installed-package tests.
    result = subprocess.run(["bazel", "query", "--noshow_progress", "--output=xml", QUERY],
                            check=True, stdout=subprocess.PIPE)
    groups: dict[str, list[str]] = {}
    for rule in ET.fromstring(result.stdout).findall("rule"):
        target = rule.attrib["name"]
        batch = rule.find("label[@name='batch']")
        action = target if batch is None else batch.attrib["value"]
        groups.setdefault(action, []).append(target)
    if not groups:
        raise ValueError("no release tests selected")
    return groups


def check_results(events: Path, targets: list[str]) -> None:
    """Bazel can succeed even when a requested test is incompatible with the platform."""
    passed = set()
    with events.open() as stream:
        for line in stream:
            event = json.loads(line)
            if "testSummary" in event:
                label = event["id"]["testSummary"]["label"]
                if event["testSummary"]["overallStatus"] != "PASSED":
                    raise ValueError(f"{label} did not pass")
                passed.add(label)
    if passed != set(targets):
        raise ValueError(f"release test coverage differs: {sorted(passed.symmetric_difference(targets))}")


def _build(out: Path, directory: Path) -> str:
    """Keep each independent build's output base private and reclaim it on exit."""
    base = out / "output-base"
    if base.exists():
        raise ValueError(f"output base already exists: {base}")
    ob = f"--output_base={base}"
    flags = (GATE, "--remote_download_outputs=toplevel", "--disk_cache=", "--remote_cache=", "--noremote_accept_cached")
    try:
        bazel(ob, "build", *flags, "//:library", "//:library_distributed")
        digest = hashlib.sha256(Path(".bazel/bin/fsla_cu13/_C.abi3.so").read_bytes()).hexdigest()
        bazel(ob, "run", *flags, "//:wheels", "--", "--out", str(directory))
        return digest
    finally:
        if base.exists():
            bazel(ob, "clean", "--nogpu_work", "--expunge")


def host(out: Path, optional: bool) -> None:
    out.mkdir(parents=True, exist_ok=False)
    bazel("test", GATE, f"--build_event_json_file={out}/host.jsonl", "//...")
    # Each checkout has one build scope. Release its gate server before starting the isolated output bases.
    bazel("shutdown")
    first, second = out / "wheels", out / "repeat"
    digest = _build(out, first)
    if digest != _build(out, second) or {p.name for p in first.iterdir()} != {p.name for p in second.iterdir()}:
        raise ValueError("inconsistent development libraries or wheel inventories")
    for path in first.iterdir():
        if path.read_bytes() != (second / path.name).read_bytes():
            raise ValueError(f"non-reproducible {path.name}")
    print("Reproduced wheels and development library", digest, flush=True)
    installed = "//tests/integration:installed_host"
    events = out / "installed.jsonl"
    bazel("test", GATE, "--nocache_test_results", "--test_output=all", f"--build_event_json_file={events}",
          f"--repo_env=FSLA_WHEEL_DIR={first}", installed)
    check_results(events, [installed])
    check = ["run", GATE, "//tools:wheels", "--", "--check", str(first)]
    if optional:
        check.append("--driver-optional")
    bazel(*check)
    for python, torch in [("3.11", "2.14.0+cpu"), ("3.10", "2.13.0+cu130"), ("3.11", "2.14.0+cu130")]:
        bazel(*check, "--python", python, "--torch", torch)


def device(out: Path) -> None:
    directory = out / "wheels"
    wheels.verify(directory)
    groups = selected()
    attempt = uuid4().hex
    evidence = out / attempt
    evidence.mkdir()
    # Submit one device action at a time. Its independent verdicts can use all the group's slots.
    for i, (action, labels) in enumerate(sorted(groups.items())):
        print(f"{action}: {len(labels)} release tests", flush=True)
        events = evidence / f"{i}.jsonl"
        bazel("test", "--config=release", "--gpu_work", f"--jobs={len(labels)}", f"--repo_env=FSLA_WHEEL_DIR={directory}",
              f"--@fsla_devtools//fsla_devtools/compare:rerun={attempt}", f"--build_event_json_file={events}", *labels)
        check_results(events, labels)
    wheels.verify(directory)
    print(f"Passed all {sum(map(len, groups.values()))} release tests. Build events in {evidence}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("host", "device"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--driver-optional", action="store_true", help="permit a driverless host check in CI")
    args = parser.parse_args()
    out = args.directory.resolve()
    commit = wheels.clean_commit()
    if args.phase == "host":
        host(out, args.driver_optional)
    else:
        if args.driver_optional:
            parser.error("--driver-optional is only for host checks")
        device(out)
    if wheels.clean_commit() != commit:
        raise ValueError("checkout changed during qualification")
    print(f"{args.phase} checks passed at {commit}")


if __name__ == "__main__":
    main()
