"""Reproduce the frozen champion using saved models, then run official packing."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from avito_rank import config as C
from avito_rank.submission import stage_submission


def run(*args):
    subprocess.run([sys.executable, "-m", *args], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Train fixed specifications before inference",
    )
    parser.add_argument(
        "--prepare-neural",
        action="store_true",
        help="Rebuild required frozen text features using the isolated semantic environment",
    )
    parser.add_argument(
        "--selection", type=Path, default=C.ROOT / "configs" / "champion.json"
    )
    parser.add_argument(
        "--stem", default="submission", help="Final artifact filename prefix"
    )
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf8"))
    champion = selection["champion"]
    if args.prepare_neural:
        interpreter = C.ROOT / ".venv-semantic" / "Scripts" / "python.exe"
        if not interpreter.exists():
            raise RuntimeError(
                "Set up .venv-semantic using README before rebuilding neural features"
            )
        blocks = {spec["block"] for spec in selection["member_specs"].values()}
        models = []
        if blocks.intersection(
            {"e5", "semantic", "rich_semantic", "e5_bge", "rich_all"}
        ):
            models.append(("e5", "avito_rank.features.semantic"))
        if blocks.intersection({"bge", "e5_bge", "rich_all", "rich_bge"}):
            models.append(("bge", "avito_rank.features.reranker"))
        for model, module in models:
            subprocess.run(
                [
                    str(interpreter),
                    str(C.ROOT / "scripts" / "download_semantic_model.py"),
                    "--model",
                    model,
                ],
                check=True,
            )
            splits = (
                [("train", C.FINAL), ("test", C.TEST_DAYS)]
                if args.refit
                else [("test", C.TEST_DAYS)]
            )
            for split, days in splits:
                subprocess.run(
                    [
                        str(interpreter),
                        "-m",
                        module,
                        "--split",
                        split,
                        "--days",
                        *map(str, days),
                        "--device",
                        "cuda",
                    ],
                    check=True,
                )
    for member in selection["members"]:
        spec = selection["member_specs"][member]
        member_path = C.RUNS / member
        member_path.mkdir(parents=True, exist_ok=True)
        spec_path = member_path / "best.json"
        if not spec_path.exists():
            spec_path.write_text(json.dumps(spec, indent=2))
        current = json.loads(spec_path.read_text())
        if current != spec:
            raise ValueError(f"Frozen specification changed: {member}")
        if spec["kind"] == "item_prior":
            run(
                "avito_rank.prior",
                "final",
                "--name",
                member,
                "--alpha",
                str(spec["alpha"]),
            )
        else:
            if spec["kind"].startswith("nn_"):
                interpreter = C.ROOT / ".venv-semantic" / "Scripts" / "python.exe"
                subprocess.run(
                    [
                        str(interpreter),
                        "-m",
                        "avito_rank.train",
                        "final" if args.refit else "infer",
                        "--name",
                        member,
                    ],
                    check=True,
                )
            else:
                run(
                    "avito_rank.train",
                    "final" if args.refit else "infer",
                    "--name",
                    member,
                )
    if "members" in selection["specification"]:
        blend_path = C.RUNS / champion / "blend.json"
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        if not blend_path.exists():
            blend_path.write_text(json.dumps(selection["specification"], indent=2))
        if json.loads(blend_path.read_text()) != selection["specification"]:
            raise ValueError("Frozen blend specification changed")
        run("avito_rank.train", "blend-final", "--name", champion)
    run("avito_rank.train", "pack", "--name", champion)
    stage_submission(champion, stem=args.stem)


if __name__ == "__main__":
    main()
