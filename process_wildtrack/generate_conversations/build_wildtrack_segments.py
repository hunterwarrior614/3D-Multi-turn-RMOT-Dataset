#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from json.encoder import INFINITY, _make_iterencode, encode_basestring, encode_basestring_ascii


WILDTRACK_FPS = 2.0


def parse_int_stem(path: Path) -> Optional[int]:
    stem = path.stem
    if stem.isdigit():
        return int(stem)
    return None


def read_descriptions(path: Path) -> Dict[int, str]:
    descriptions: Dict[int, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            parts = text.split(maxsplit=1)
            if len(parts) != 2:
                continue
            if not parts[0].isdigit():
                continue
            descriptions[int(parts[0])] = parts[1].strip()
    return descriptions


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def list_frame_ids(boxes_root: Path) -> List[int]:
    frame_ids = []
    for path in boxes_root.glob("*.json"):
        frame = parse_int_stem(path)
        if frame is not None:
            frame_ids.append(frame)
    frame_ids.sort()
    return frame_ids


def load_boxes_by_frame(boxes_root: Path, frame_ids: List[int]) -> Dict[int, list]:
    boxes_by_frame: Dict[int, list] = {}
    for frame in frame_ids:
        path = boxes_root / f"{frame:08d}.json"
        if not path.exists():
            boxes_by_frame[frame] = []
            continue
        data = load_json(path)
        boxes_by_frame[frame] = data if isinstance(data, list) else []
    return boxes_by_frame


def visible_cameras_for_person(person_record: dict) -> Set[int]:
    visible: Set[int] = set()
    for view in person_record.get("views", []):
        xmin = int(view.get("xmin", -1))
        ymin = int(view.get("ymin", -1))
        xmax = int(view.get("xmax", -1))
        ymax = int(view.get("ymax", -1))
        if min(xmin, ymin, xmax, ymax) < 0:
            continue
        if xmax <= xmin or ymax <= ymin:
            continue
        view_num = view.get("viewNum")
        if view_num is None:
            continue
        visible.add(int(view_num) + 1)
    return visible


def load_visibility_by_frame(positions_root: Path, frame_ids: List[int]) -> Dict[int, Dict[int, Set[int]]]:
    visibility_by_frame: Dict[int, Dict[int, Set[int]]] = {}
    for frame in frame_ids:
        path = positions_root / f"{frame:08d}.json"
        if not path.exists():
            visibility_by_frame[frame] = {}
            continue
        data = load_json(path)
        frame_map: Dict[int, Set[int]] = {}
        if isinstance(data, list):
            for record in data:
                person_id = record.get("personID")
                if person_id is None:
                    continue
                cams = visible_cameras_for_person(record)
                frame_map[int(person_id)] = cams
        visibility_by_frame[frame] = frame_map
    return visibility_by_frame


def build_camera_frame_map(images_root: Path, camera_ids: Set[int]) -> Dict[int, Dict[int, str]]:
    camera_frame_map: Dict[int, Dict[int, str]] = {}
    for cam_id in sorted(camera_ids):
        cam_dir = images_root / f"C{cam_id}"
        if not cam_dir.exists():
            camera_frame_map[cam_id] = {}
            continue
        frame_map: Dict[int, str] = {}
        for path in cam_dir.iterdir():
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            frame = parse_int_stem(path)
            if frame is None:
                continue
            frame_map[frame] = str(path)
        camera_frame_map[cam_id] = frame_map
    return camera_frame_map


def parse_camera_ids(raw: str) -> Set[int]:
    camera_ids: Set[int] = set()
    for item in raw.split(","):
        text = item.strip()
        if text.isdigit():
            camera_ids.add(int(text))
    return camera_ids


def round2(value: float) -> float:
    return round(float(value), 2)


class TwoDecimalEncoder(json.JSONEncoder):
    """JSON encoder that always writes floats with exactly two decimal places."""

    def iterencode(self, o, _one_shot=False):
        if self.check_circular:
            markers = {}
        else:
            markers = None

        if self.ensure_ascii:
            _encoder = encode_basestring_ascii
        else:
            _encoder = encode_basestring

        def floatstr(value, allow_nan=self.allow_nan, _inf=INFINITY, _neginf=-INFINITY):
            if value != value:
                text = "NaN"
            elif value == _inf:
                text = "Infinity"
            elif value == _neginf:
                text = "-Infinity"
            else:
                return format(value, ".2f")

            if not allow_nan:
                raise ValueError(
                    "Out of range float values are not JSON compliant: " + repr(value)
                )
            return text

        _iterencode = _make_iterencode(
            markers,
            self.default,
            _encoder,
            self.indent,
            floatstr,
            self.key_separator,
            self.item_separator,
            self.sort_keys,
            self.skipkeys,
            _one_shot,
        )
        return _iterencode(o, 0)


def dump_json_two_decimals(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(
            payload,
            f,
            ensure_ascii=True,
            indent=2,
            cls=TwoDecimalEncoder,
        )


def build_segment(
    clip_frames: List[int],
    boxes_by_frame: Dict[int, list],
    descriptions: Dict[int, str],
) -> dict:
    clip_len = len(clip_frames)
    people: Dict[int, dict] = {}

    for clip_idx, frame in enumerate(clip_frames):
        for record in boxes_by_frame.get(frame, []):
            person_id = record.get("personID")
            if person_id is None:
                continue
            person_id = int(person_id)

            bbox3d = record.get("bbox3d", {})
            center = bbox3d.get("center")
            size = bbox3d.get("size")
            yaw = bbox3d.get("yaw")
            if not isinstance(center, list) or len(center) != 3:
                continue
            if not isinstance(size, list) or len(size) != 3:
                continue
            if yaw is None:
                yaw = 0.0

            item = people.get(person_id)
            if item is None:
                description = descriptions.get(
                    person_id, "A pedestrian with unclear appearance details."
                )
                item = {
                    "id": person_id,
                    "description": description,
                    "dimensions": {
                        "length": round2(size[0]),
                        "width": round2(size[1]),
                        "height": round2(size[2]),
                    },
                    "trajectory": [],
                }
                people[person_id] = item

            item["trajectory"].append(
                {
                    "time": round(clip_idx / WILDTRACK_FPS, 3),
                    "x": round2(center[0]),
                    "y": round2(center[1]),
                    "z": round2(center[2]),
                    "yaw": round2(yaw),
                }
            )

    # Keep deterministic ordering and stable sparse traces.
    for person_id in list(people.keys()):
        people[person_id]["trajectory"].sort(key=lambda x: x["time"])

    return {
        "world_coordinate_system": {
            "x": "ground-plane axis in meters",
            "y": "ground-plane axis in meters",
            "z": "upward height in meters",
            "yaw": "rotation angle around z-axis in radians, measured counterclockwise from positive x-axis",
        },
        "frame_count": clip_len,
        "pedestrians": [people[k] for k in sorted(people.keys())],
    }


def select_one_keyframe_per_camera(
    clip_frames: List[int],
    camera_ids: Set[int],
    camera_frame_map: Dict[int, Dict[int, str]],
) -> List[dict]:
    if not clip_frames or not camera_ids:
        return []

    idx_by_frame = {frame: idx for idx, frame in enumerate(clip_frames)}
    sorted_cameras = sorted(camera_ids)
    mid_frame = clip_frames[len(clip_frames) // 2]

    common_frames = set(clip_frames)
    for cam_id in sorted_cameras:
        frame_map = camera_frame_map.get(cam_id, {})
        available = {frame for frame in clip_frames if frame in frame_map}
        if not available:
            return []
        common_frames &= available

    if not common_frames:
        return []

    synced_frame = min(common_frames, key=lambda f: (abs(idx_by_frame[f] - idx_by_frame[mid_frame]), idx_by_frame[f]))

    selected: List[Tuple[int, int, str]] = []
    for cam_id in sorted_cameras:
        frame_map = camera_frame_map[cam_id]
        selected.append((cam_id, synced_frame, frame_map[synced_frame]))

    selected.sort(key=lambda x: idx_by_frame[x[1]])

    return [
        {
            "frame": frame,
            "clip_index": idx_by_frame[frame],
            "camera_id": cam_id,
            "path": path,
        }
        for cam_id, frame, path in selected
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build sliding-window WildTrack segments with 3D boxes, descriptions, and keyframes."
    )
    parser.add_argument(
        "--boxes-root",
        type=Path,
        default=Path("/mnt/datasets/djy/WildTrack/annotations_3d_world"),
        help="Directory containing per-frame 3D box JSON files.",
    )
    parser.add_argument(
        "--positions-root",
        type=Path,
        default=Path("/mnt/datasets/djy/WildTrack/annotations_positions"),
        help="Directory containing per-frame visibility JSON files.",
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        default=Path("/mnt/datasets/djy/WildTrack/Image_subsets"),
        help="Directory containing camera folders C1..C7.",
    )
    parser.add_argument(
        "--descriptions",
        type=Path,
        default=Path(
            "/home/djy/feng/process_wildtrack/generate_text_description/output_text_description/0000.txt"
        ),
        help="Text description file with `personID description` per line.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/mnt/datasets/djy/WildTrack/wildtrack_segments"),
        help="Output directory for segment JSON and keyframe metadata.",
    )
    parser.add_argument("--clip-len", type=int, default=8, help="Sliding window length.")
    parser.add_argument("--stride", type=int, default=8, help="Sliding window stride.")
    parser.add_argument(
        "--camera-ids",
        type=str,
        default="1,2,3,4,5,6,7",
        help="Comma-separated camera ids used for keyframes.",
    )
    parser.add_argument(
        "--num-keyframes", "--max-keyframes", dest="num_keyframes", type=int, default=4, help="Deprecated: ignored in multi-view mode (always one keyframe per selected camera)."
    )
    parser.add_argument(
        "--max-segments", type=int, default=0, help="Limit number of written segments (0=no limit)."
    )
    args = parser.parse_args()

    if args.clip_len <= 0 or args.stride <= 0:
        raise ValueError("clip-len and stride must be positive.")
    if not args.boxes_root.exists():
        raise FileNotFoundError(f"boxes root not found: {args.boxes_root}")
    if not args.positions_root.exists():
        raise FileNotFoundError(f"positions root not found: {args.positions_root}")
    if not args.images_root.exists():
        raise FileNotFoundError(f"images root not found: {args.images_root}")
    if not args.descriptions.exists():
        raise FileNotFoundError(f"descriptions file not found: {args.descriptions}")

    frame_ids = list_frame_ids(args.boxes_root)
    if len(frame_ids) < args.clip_len:
        raise RuntimeError(
            f"Not enough frames ({len(frame_ids)}) for clip length {args.clip_len}."
        )

    descriptions = read_descriptions(args.descriptions)
    boxes_by_frame = load_boxes_by_frame(args.boxes_root, frame_ids)
    visibility_by_frame = load_visibility_by_frame(args.positions_root, frame_ids)

    camera_ids = parse_camera_ids(args.camera_ids)
    if not camera_ids:
        raise ValueError("No valid camera ids provided.")
    camera_frame_map = build_camera_frame_map(args.images_root, camera_ids)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    total_written = 0
    for start_idx in range(0, len(frame_ids) - args.clip_len + 1, args.stride):
        end_idx = start_idx + args.clip_len - 1
        clip_frames = frame_ids[start_idx : end_idx + 1]

        segment = build_segment(clip_frames, boxes_by_frame, descriptions)
        keyframes = select_one_keyframe_per_camera(
            clip_frames,
            camera_ids,
            camera_frame_map,
        )

        # Require synchronized timestamp across selected cameras.
        if len(keyframes) != len(camera_ids):
            continue

        start_frame = clip_frames[0]
        end_frame = clip_frames[-1]
        segment_path = args.out_dir / f"segment_{start_frame:08d}-{end_frame:08d}.json"
        keyframes_path = args.out_dir / f"segment_{start_frame:08d}-{end_frame:08d}.keyframes.json"

        dump_json_two_decimals(segment_path, segment)
        dump_json_two_decimals(keyframes_path, keyframes)

        total_written += 1
        if args.max_segments and total_written >= args.max_segments:
            break

    print(f"[Done] Wrote {total_written} segments to {args.out_dir}")


if __name__ == "__main__":
    main()
