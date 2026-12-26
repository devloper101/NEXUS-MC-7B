"""Prepare a local video manifest and optional JPEG frame cache."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nexus_mc.video_data import EXTENSIONS, extract_frames, read_manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument("--annotations", type=Path, help="JSONL with video paths relative to --videos")
    p.add_argument("--interval", type=float, default=1.0)
    a = p.parse_args()
    if not a.videos.is_dir() or a.interval <= 0:
        p.error("An existing video directory and positive interval are required")
    if a.annotations:
        records = read_manifest(a.annotations)
    else:
        records = [{"video": str(v.relative_to(a.videos))} for v in sorted(a.videos.rglob("*"))
                   if v.is_file() and v.suffix.lower() in EXTENSIONS]
    a.out.mkdir(parents=True, exist_ok=False)
    cache = {}
    written = 0
    with (a.out / "manifest.jsonl").open("x", encoding="utf-8") as f:
        for record in records:
            try:
                video = (a.videos / record["video"]).resolve()
                if video not in cache:
                    key = hashlib.sha256(str(video).encode()).hexdigest()[:20]
                    frames = extract_frames(video, a.out / "frames" / key, a.interval)
                    for entry in frames:
                        entry["path"] = str(Path("frames") / key / entry["path"])
                    cache[video] = frames
                row = dict(record, video=__import__("os").path.relpath(video, a.out.resolve()),
                           frames=cache[video])
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
            except (ValueError, OSError, KeyError) as exc:
                print(f"Skipping record: {exc}", file=sys.stderr)
    print(f"Wrote {written} records to {a.out / 'manifest.jsonl'}")
    if not written:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
