"""Local video decoding and dataset preparation. OpenCV is imported lazily."""
import json
from pathlib import Path
import numpy as np

EXTENSIONS = {".mp4", ".mkv", ".avi"}


def _cv():
    import cv2
    return cv2


def _open(path):
    cv = _cv()
    path = Path(path)
    if path.suffix.lower() not in EXTENSIONS or not path.is_file():
        raise ValueError(f"Unsupported or missing video: {path}")
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {path}")
    return cap


def sample_video(path, count, size, start=0.0, end=None):
    """Seek to evenly spaced frames within a time range, returning RGB float tensors as numpy."""
    if count < 1 or size < 1 or start < 0 or (end is not None and end <= start):
        raise ValueError("Invalid sampling parameters")
    cv = _cv()
    cap = _open(path)
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0 or total < 1:
            raise ValueError(f"Invalid video metadata: {path}")
        first = min(int(start * fps), total)
        last = min(int(np.ceil(end * fps)) - 1, total-1) if end is not None else total-1
        if first > last:
            raise ValueError("Timestamp range is outside video")
        indices = np.linspace(first, last, count).round().astype(int)
        frames = []
        for index in indices:
            cap.set(cv.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ValueError(f"Cannot decode frame {index}: {path}")
            frames.append(cv.cvtColor(cv.resize(frame, (size, size)), cv.COLOR_BGR2RGB))
        return np.stack(frames).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    finally:
        cap.release()


def extract_frames(path, output_dir, interval):
    """Stream one frame per interval to JPEG, returning relative names and timestamps."""
    if interval <= 0:
        raise ValueError("Interval must be positive")
    cv = _cv()
    cap = _open(path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid frame rate")
        index, next_time = 0, 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = index / fps
            if timestamp + 1e-8 >= next_time:
                name = f"{index:08d}.jpg"
                if not cv.imwrite(str(out / name), frame):
                    raise OSError(f"Cannot write {out / name}")
                records.append({"path": name, "time": timestamp})
                next_time = (int(timestamp / interval) + 1) * interval
            index += 1
        if not records:
            raise ValueError(f"No decodable frames: {path}")
        return records
    finally:
        cap.release()


def sample_cached(record, manifest_dir, count, size):
    cv = _cv()
    entries = record["frames"]
    if not entries:
        raise ValueError("Empty frame list")
    start, end = record.get("start", 0), record.get("end")
    entries = [e for e in entries if e["time"] >= start and (end is None or e["time"] < end)]
    if not entries:
        raise ValueError("No cached frames in timestamp range")
    frames = []
    for i in np.linspace(0, len(entries)-1, count).round().astype(int):
        path = Path(manifest_dir) / entries[i]["path"]
        frame = cv.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot read cached frame: {path}")
        frames.append(cv.cvtColor(cv.resize(frame, (size, size)), cv.COLOR_BGR2RGB))
    return np.stack(frames).transpose(0, 3, 1, 2).astype(np.float32) / 255.0


def sample_image(path, count, size):
    """Represent a still screenshot as repeated frames in the shared visual interface."""
    if count < 1 or size < 1:
        raise ValueError("Count and size must be positive")
    cv = _cv()
    image = cv.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    image = cv.cvtColor(cv.resize(image, (size, size)), cv.COLOR_BGR2RGB)
    image = image.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.repeat(image[None], count, axis=0)


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]
