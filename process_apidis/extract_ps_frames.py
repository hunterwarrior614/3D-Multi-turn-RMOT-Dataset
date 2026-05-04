#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2


def parse_frame_times(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    times = []
    for frame in root.findall(".//frame"):
        time_el = frame.find("time")
        if time_el is None or not time_el.text:
            continue
        times.append(time_el.text.strip())
    return times


def extract_frames(video_path: Path, xml_path: Path, out_dir: Path):
    times = parse_frame_times(xml_path)
    if not times:
        raise RuntimeError(f"No frame times found in {xml_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video {video_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx >= len(times):
            break
        ts = times[idx].replace(",", "").replace(" ", "")
        out_path = out_dir / f"{idx:06d}_{ts}.jpg"
        cv2.imwrite(str(out_path), frame)
        idx += 1

    cap.release()

    if idx != len(times):
        print(
            f"Warning: frames extracted ({idx}) != timestamps ({len(times)}). "
            f"Video: {video_path.name}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Extract all frames and name by timestamp from APIDIS ps metadata."
    )
    parser.add_argument(
        "--ps-dir",
        type=Path,
        required=True,
        help="Directory containing *-ps_*.avi and matching .objects.xml",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for extracted frames",
    )
    args = parser.parse_args()

    ps_dir = args.ps_dir
    out_dir = args.out_dir

    videos = sorted(ps_dir.glob("*-ps_*.avi"))
    if not videos:
        raise RuntimeError(f"No ps videos found in {ps_dir}")

    for video in videos:
        xml_path = video.with_suffix(".objects.xml")
        if not xml_path.exists():
            print(f"Skipping {video.name}: missing {xml_path.name}")
            continue
        camera_out = out_dir / video.stem
        print(f"Extracting {video.name} -> {camera_out}")
        extract_frames(video, xml_path, camera_out)


if __name__ == "__main__":
    main()
