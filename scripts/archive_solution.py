"""Archive reproducible source and aggregate reports, excluding data/models/secrets."""

import zipfile

from avito_rank import config as C


def main():
    destination = C.ARTIFACTS / "final" / "solution-source.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.zip")
    files = [
        C.ROOT / name
        for name in [
            "README.md",
            "main.py",
            "pyproject.toml",
            "uv.lock",
            ".gitignore",
            ".python-version",
        ]
    ]
    for folder in [
        "src",
        "scripts",
        "tests",
        "notebooks",
        "reports",
        "requirements",
        "configs",
    ]:
        for path in (C.ROOT / folder).rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(C.ROOT)
            if any(
                part.startswith(".") or part in {"__pycache__", "examples"}
                for part in relative.parts
            ):
                continue
            if path.suffix.lower() in {
                ".pyc",
                ".joblib",
                ".cbm",
                ".safetensors",
                ".parquet",
                ".gz",
            }:
                continue
            files.append(path)
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            archive.write(path, path.relative_to(C.ROOT))
    temporary.replace(destination)
    print("SOURCE ARCHIVE", destination, "files", len(set(files)))


if __name__ == "__main__":
    main()
