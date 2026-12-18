from __future__ import annotations

import tarfile
import tempfile
import urllib.request
from pathlib import Path

DIR = Path("data/raw")

OPENDATA_BRANCH = "master"
OPENDATA_ARCHIVE = f"https://github.com/SkillCorner/opendata/archive/refs/heads/{OPENDATA_BRANCH}.tar.gz"
OPENDATA_MEDIA = f"https://media.githubusercontent.com/media/SkillCorner/opendata/{OPENDATA_BRANCH}/data"

BODYPOSE_URL = "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main/raw/{match_id}.jsonl.zip"
BODYPOSE_MATCHES = ("1925299", "1996435")

LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(url, partial)
    partial.replace(path)


def fetch_opendata() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "opendata.tar.gz"

        download(OPENDATA_ARCHIVE, archive)

        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                parts = member.name.split("/")

                if len(parts) < 3 or parts[1] != "data":
                    continue

                member.name = "/".join(parts[2:])
                tar.extract(member, DIR, filter="data")


def resolve_lfs_pointers() -> None:
    for path in DIR.rglob("*"):

        if not path.is_file():
            continue

        with path.open("rb") as f:
            if f.read(len(LFS_POINTER)) != LFS_POINTER:
                continue

        download(f"{OPENDATA_MEDIA}/{path.relative_to(DIR).as_posix()}", path)


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)

    if not (DIR / "matches.json").exists():
        fetch_opendata()

    resolve_lfs_pointers()

    for match_id in BODYPOSE_MATCHES:
        path = DIR / "bodypose" / f"{match_id}.jsonl.zip"

        if not path.exists():
            download(BODYPOSE_URL.format(match_id=match_id), path)


if __name__ == "__main__":
    main()
