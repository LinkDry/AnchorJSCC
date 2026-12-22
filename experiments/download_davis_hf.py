"""Download and audit continuous DAVIS-2017 raw MP4 videos."""
from __future__ import annotations
import argparse, hashlib, json, os, urllib.error, urllib.request
from pathlib import Path
import cv2

REPO_API = "https://huggingface.co/api/datasets/emirkisa/DAVIS-2017-480p-mp4"
RAW_SUFFIX = "_raw_24fps.mp4"

def fetch_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "AnchorJSCC/round4"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def content_length(url: str) -> int:
    last_error = None
    for attempt in range(6):
        try:
            request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "AnchorJSCC/round4"})
            with urllib.request.urlopen(request, timeout=60) as response:
                value = response.headers.get("Content-Length")
                if value is None:
                    raise RuntimeError(f"Missing Content-Length for {url}")
                return int(value)
        except Exception as error:
            last_error = error
            import time
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to query {url}: {last_error}")
def download_resumable(url: str, path: Path, expected: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.stat().st_size if path.exists() else 0
    if existing > expected:
        path.unlink(); existing = 0
    if existing == expected:
        return
    headers = {"User-Agent": "AnchorJSCC/round4"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    try:
        response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
    except urllib.error.HTTPError as error:
        if existing and error.code == 416:
            path.unlink(); return download_resumable(url, path, expected)
        raise
    with response, path.open("ab" if existing else "wb") as handle:
        while True:
            block = response.read(1024 * 1024)
            if not block: break
            handle.write(block)
    if path.stat().st_size != expected:
        raise RuntimeError(f"Incomplete download {path}: {path.stat().st_size}/{expected}")

def inspect_video(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened(): raise RuntimeError(f"OpenCV cannot open {path}")
    details = {"frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
               "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
               "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
               "fps": float(capture.get(cv2.CAP_PROP_FPS))}
    capture.release()
    if min(details["frames"], details["width"], details["height"]) <= 0 or details["fps"] <= 0:
        raise RuntimeError(f"Invalid video metadata for {path}")
    return details

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("datasets/DAVIS-HF"))
    parser.add_argument("--train-list", type=Path, default=Path("datasets/DAVIS/ImageSets/2017/train.txt"))
    parser.add_argument("--base-url", default="https://huggingface.co")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    video_dir = args.output / "videos"; video_dir.mkdir(exist_ok=True)
    metadata = fetch_json(REPO_API)
    names = sorted(item["rfilename"] for item in metadata.get("siblings", []) if item.get("rfilename", "").endswith(RAW_SUFFIX))
    if args.limit: names = names[:args.limit]
    train = {line.strip() for line in args.train_list.read_text(encoding="utf-8").splitlines() if line.strip()}
    sequences = {name[:-len(RAW_SUFFIX)] for name in names}
    missing_train = sorted(train - sequences)
    if missing_train and not args.limit: raise RuntimeError(f"Train sequences missing from HF release: {missing_train}")
    if len(names) != 90 and not args.limit: raise RuntimeError(f"Expected 90 raw videos, found {len(names)}")
    records = []
    for index, name in enumerate(names, 1):
        sequence = name[:-len(RAW_SUFFIX)]
        url = f"{args.base_url}/datasets/emirkisa/DAVIS-2017-480p-mp4/resolve/main/{name}?download=true"
        target = video_dir / name; expected = content_length(url); download_resumable(url, target, expected)
        record = {"sequence": sequence, "split": "train" if sequence in train else "val",
                  "file": str(target.relative_to(args.output)).replace(os.sep, "/"),
                  "url": url, "bytes": expected, "sha256": sha256(target), **inspect_video(target)}
        records.append(record)
        print(f"[{index:02d}/{len(names):02d}] {sequence}: {record['frames']} frames, {expected / 1e6:.2f} MB", flush=True)
        (args.output / "manifest.json").write_text(json.dumps({"dataset": metadata["id"], "records": records}, indent=2), encoding="utf-8")
    summary = {"dataset": metadata["id"], "count": len(records),
               "train": sum(record["split"] == "train" for record in records),
               "val": sum(record["split"] == "val" for record in records),
               "frames": sum(record["frames"] for record in records),
               "bytes": sum(record["bytes"] for record in records)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output / "train.txt").write_text("\n".join(sorted(train)) + "\n", encoding="utf-8")
    (args.output / "val.txt").write_text("\n".join(sorted(sequences - train)) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__": main()
