"""Download fixed public neural models; never upload competition data."""

import argparse
import json
import os

from avito_rank import config as C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["e5", "bge"], default="e5")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(C.ROOT / ".cache" / "huggingface"))
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import snapshot_download

    if args.model == "e5":
        repo, revision, license_name, max_length, filename = (
            C.E5_MODEL,
            C.E5_REVISION,
            "MIT",
            C.E5_MAX_LENGTH,
            "semantic_model.json",
        )
    else:
        repo, revision, license_name, max_length, filename = (
            C.BGE_MODEL,
            C.BGE_REVISION,
            "Apache-2.0",
            C.BGE_MAX_LENGTH,
            "reranker_model.json",
        )
    path = snapshot_download(
        repo,
        revision=revision,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "tokenizer*",
            "sentencepiece*",
            "*.model",
            "1_Pooling/*",
        ],
    )
    receipt = {
        "repo": repo,
        "revision": revision,
        "local_path": path,
        "license": license_name,
        "source": f"https://huggingface.co/{repo}",
        "max_length": max_length,
    }
    (C.ARTIFACTS / filename).write_text(json.dumps(receipt, indent=2))
    print("Public model cached at", path)


if __name__ == "__main__":
    main()
