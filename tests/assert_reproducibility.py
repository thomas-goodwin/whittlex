"""Check that two runs with the same inputs produce identical numerical artifacts."""

import argparse
import json
from pathlib import Path


def comparable_manifest(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["settings"].pop("workers")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()

    reference = comparable_manifest(args.reference)
    replay = comparable_manifest(args.replay)
    if reference != replay:
        differing = sorted(key for key in reference.keys() | replay.keys()
                           if reference.get(key) != replay.get(key))
        raise SystemExit(f"Run manifests differ in: {', '.join(differing)}")

    configurations = reference["configurations"]
    for name in configurations:
        original = args.reference / name
        repeated = args.replay / name
        settings = json.loads((original / "run.json").read_text())
        outputs = ["run.json", "forecasts.csv", "scores.csv"]
        if settings.get("posterior_fit") == "initial_window_only":
            outputs.append("initial_posterior_draws.npy")
        for output in outputs:
            target = repeated / output
            if not target.is_file() or (original / output).read_bytes() != target.read_bytes():
                raise SystemExit(f"Reproduction failed for {name}/{output}")
    print(f"Exact match across {len(configurations)} configurations")


if __name__ == "__main__":
    main()
