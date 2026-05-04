#!/usr/bin/env python3
import argparse
import base64
import json
import os
import time
import random
from pathlib import Path
from typing import Dict, List, Tuple

from openai import OpenAI


SEGMENTS_DIR = Path("/mnt/datasets/djy/APIDIS/apidis-metadata/ps_segments")
SCRIPT_DIR = Path(__file__).resolve().parent
PROMPT_PATHS = {
    "short": SCRIPT_DIR / "prompt-short.md",
    "long": SCRIPT_DIR / "prompt-long.md",
}
FEW_SHOT_PATHS = {
    "short": SCRIPT_DIR / "few-shot-short.json",
    "long": SCRIPT_DIR / "few-shot-long.json",
}
OUTPUT_DIRS = {
    "short": SCRIPT_DIR / "output_conversations_short",
    "long": SCRIPT_DIR / "output_conversations_long",
}
API_MODEL = "qwen3-max"
MAX_NEW_TOKENS = 65536
MAX_SEGMENTS = 0
SLEEP_S = 0.2
PROGRESS_EVERY = 10


def encode_image_to_data_url(image_path: str) -> str:
    ext = os.path.splitext(image_path)[1].lower()
    mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else "image/png"
    with open(image_path, "rb") as f:
        data = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{data}"


def load_prompt(path: Path) -> str:
    with path.open("r", encoding="utf-8") as f:
        return f.read().strip()


def load_few_shot_examples(path: Path) -> List[str]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [
            item["content"]
            for item in data
            if isinstance(item, dict) and "content" in item
        ]
    return []


def inject_few_shots(prompt_text: str, examples: List[str]) -> str:
    if not examples:
        return prompt_text

    block = "\n\n".join(examples)
    marker = "Here are some few shot examples for you to learn."
    tail_marker = "Now, generate a multi‑turn conversation in JSON format based on the provided visual frames and JSON data."
    return f"{prompt_text}\n\n{marker}\n\n{block}\n\n{tail_marker}"


def list_segment_files(segments_dir: Path) -> List[Path]:
    segment_files = sorted(segments_dir.glob("segment_*.json"))
    return [path for path in segment_files if not path.name.endswith(".keyframes.json")]


def load_keyframes(segment_path: Path) -> List[dict]:
    keyframes_path = segment_path.with_name(f"{segment_path.stem}.keyframes.json")
    if not keyframes_path.exists():
        raise FileNotFoundError(f"keyframes not found: {keyframes_path}")
    with keyframes_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"keyframes must be a list: {keyframes_path}")
    return data


def build_messages(prompt_text: str, segment: dict, keyframe_paths: List[str]):
    content = []
    for path in keyframe_paths:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": encode_image_to_data_url(path)},
            }
        )
    json_str = json.dumps(segment, ensure_ascii=True, indent=2)
    content.append({"type": "text", "text": json_str})
    return [{"role": "system", "content": prompt_text}, {"role": "user", "content": content}]


def generate_conversation(
    client: OpenAI, model: str, messages: list, max_tokens: int
) -> Tuple[str, Dict[str, int]]:
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        extra_body={"enable_thinking": False},
    )
    usage = completion.usage
    usage_info = {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }
    return completion.choices[0].message.content.strip(), usage_info


def format_token_k(tokens: int) -> str:
    return f"{tokens / 1000:.2f}K"


def parse_segment_range(name: str) -> tuple[int, int] | None:
    if not name.startswith("segment_"):
        return None
    suffix = name[len("segment_") :]
    parts = suffix.split("-", 1)
    if len(parts) != 2:
        return None
    if not parts[0].isdigit() or not parts[1].isdigit():
        return None
    return int(parts[0]), int(parts[1])


def resolve_mode_paths(
    temporal_mode: str,
    prompt_path: Path | None,
    few_shot_path: Path | None,
    out_dir: Path | None,
) -> tuple[Path, Path, Path]:
    resolved_prompt = prompt_path if prompt_path is not None else PROMPT_PATHS[temporal_mode]
    resolved_few_shot = few_shot_path if few_shot_path is not None else FEW_SHOT_PATHS[temporal_mode]
    resolved_out_dir = out_dir if out_dir is not None else OUTPUT_DIRS[temporal_mode]
    return resolved_prompt, resolved_few_shot, resolved_out_dir


def run_pipeline(
    segments_dir: Path,
    prompt_path: Path,
    few_shot_path: Path,
    out_dir: Path,
    api_model: str,
    max_new_tokens: int,
    max_segments: int,
    sleep_s: float,
    progress_every: int,
    skip_existing: bool,
):
    print("[Init] Loading prompt and segments...")
    print(f"[Init] prompt: {prompt_path}")
    print(f"[Init] few-shot: {few_shot_path}")
    prompt_text = load_prompt(prompt_path)
    few_shots = load_few_shot_examples(few_shot_path)
    if few_shots:
        print(f"[Init] Loaded {len(few_shots)} few-shot examples (will sample 2 for each clip).")

    segment_files = list_segment_files(segments_dir)
    if not segment_files:
        raise RuntimeError(f"No segment files found in {segments_dir}")

    if max_segments:
        segment_files = segment_files[:max_segments]

    print(
        "[Init] Loaded prompt and segments: "
        f"{len(segment_files)} segments"
    )

    api_key = "sk-50d57ebca0fe45c29c5e6591fcb93bfd"
    if not api_key:
        raise RuntimeError("QWEN_API_KEY is not set.")

    print("[Init] Initializing Qwen API client...")
    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    print("[Init] API client ready.")

    model_dir = out_dir / f"ps_{api_model}"
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Init] Output directory: {model_dir}")

    token_totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    processed_segments = 0
    skipped_segments = 0

    start_time = time.monotonic()
    for idx, path in enumerate(segment_files, start=1):
        seg_range = parse_segment_range(path.stem)
        if seg_range:
            start, end = seg_range
            segment_name = f"{start:06d}-{end:06d}"
        else:
            segment_name = path.stem.replace("segment_", "")

        segment_dir = model_dir / segment_name
        out_path = segment_dir / "output_conversations.json"

        # Resume mode: skip already generated segments before heavy work/API call.
        if skip_existing and out_path.exists():
            skipped_segments += 1
            print("=" * 60)
            if seg_range:
                print(f"[Clip] Start={start} End={end}")
            else:
                print(f"[Clip] Segment={path.stem}")
            print(f"[Clip] Output exists, skipping: {out_path}")
            continue

        if seg_range:
            print("=" * 60)
            print(f"[Clip] Start={start} End={end}")
        else:
            print("=" * 60)
            print(f"[Clip] Segment={path.stem}")

        with path.open("r", encoding="utf-8") as f:
            segment = json.load(f)

        keyframes = load_keyframes(path)
        keyframe_paths = [item.get("path") for item in keyframes if item.get("path")]
        if not keyframe_paths:
            print("[Clip] No keyframes found, skipping.")
            continue
        print(f"[Clip] Keyframes selected: {len(keyframe_paths)}")

        # Randomly select few-shot examples for this clip
        current_prompt = prompt_text
        if few_shots:
            k = min(len(few_shots), 2)
            selected = random.sample(few_shots, k)
            current_prompt = inject_few_shots(prompt_text, selected)

        messages = build_messages(current_prompt, segment, keyframe_paths)
        print("[Clip] Running generation...")
        gen_start = time.perf_counter()
        conversation, usage = generate_conversation(
            client, api_model, messages, max_new_tokens
        )
        gen_elapsed = time.perf_counter() - gen_start
        print(f"[Clip] Generation done in {gen_elapsed:.2f}s. Writing outputs...")
        print(
            "[Token] "
            f"prompt={format_token_k(usage['prompt_tokens'])} "
            f"completion={format_token_k(usage['completion_tokens'])} "
            f"total={format_token_k(usage['total_tokens'])}"
        )
        token_totals["prompt_tokens"] += usage["prompt_tokens"]
        token_totals["completion_tokens"] += usage["completion_tokens"]
        token_totals["total_tokens"] += usage["total_tokens"]
        processed_segments += 1

        segment_dir.mkdir(parents=True, exist_ok=True)

        with out_path.open("w", encoding="utf-8") as f:
            f.write(conversation)

        meta_path = segment_dir / "input_data.json"
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(segment, f, ensure_ascii=True, indent=2)

        prompt_out = segment_dir / "input_prompt.txt"
        with prompt_out.open("w", encoding="utf-8") as f:
            f.write(current_prompt)

        keyframes_out = segment_dir / "input_keyframes.txt"
        if seg_range:
            keyframe_indices = [
                int(info.get("frame")) - start
                for info in keyframes
                if info.get("frame") is not None
            ]
        else:
            keyframe_indices = [
                int(info.get("frame"))
                for info in keyframes
                if info.get("frame") is not None
            ]
        with keyframes_out.open("w", encoding="utf-8") as f:
            f.write(" ".join(str(idx) for idx in keyframe_indices))

        if progress_every > 0 and (idx % progress_every == 0 or idx == len(segment_files)):
            elapsed = time.monotonic() - start_time
            print(f"[Progress] {idx}/{len(segment_files)} elapsed={elapsed:.1f}s", flush=True)

        if sleep_s > 0:
            time.sleep(sleep_s)

    print("=" * 60)
    print(
        f"[Summary] segments={processed_segments} "
        f"skipped={skipped_segments} "
        f"prompt={format_token_k(token_totals['prompt_tokens'])} "
        f"completion={format_token_k(token_totals['completion_tokens'])} "
        f"total={format_token_k(token_totals['total_tokens'])}"
    )


def main():
    parser = argparse.ArgumentParser(description="Generate APIDIS PS multi-turn conversations.")
    parser.add_argument("--segments-dir", type=Path, default=SEGMENTS_DIR, help="Directory with segment JSON files.")
    parser.add_argument(
        "--temporal-mode",
        type=str,
        choices=["short", "long"],
        default="short",
        help="Temporal mode used to select default prompt/few-shot/output directories.",
    )
    parser.add_argument(
        "--prompt-path",
        type=Path,
        default=None,
        help="Optional prompt file path override. If omitted, uses mode default.",
    )
    parser.add_argument(
        "--few-shot-path",
        type=Path,
        default=None,
        help="Optional few-shot JSON path override. If omitted, uses mode default.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output root override. If omitted, uses mode default.",
    )
    parser.add_argument("--api-model", type=str, default=API_MODEL, help="Qwen model name.")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS, help="Maximum generation tokens.")
    parser.add_argument("--max-segments", type=int, default=MAX_SEGMENTS, help="Limit number of segments (0=no limit).")
    parser.add_argument("--sleep-s", type=float, default=SLEEP_S, help="Sleep seconds between requests.")
    parser.add_argument("--progress-every", type=int, default=PROGRESS_EVERY, help="Print progress every N segments.")
    parser.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip segments that already have output_conversations.json (default: enabled).",
    )
    args = parser.parse_args()

    resolved_prompt_path, resolved_few_shot_path, resolved_out_dir = resolve_mode_paths(
        temporal_mode=args.temporal_mode,
        prompt_path=args.prompt_path,
        few_shot_path=args.few_shot_path,
        out_dir=args.out_dir,
    )

    if not args.segments_dir.exists():
        raise FileNotFoundError(f"segments dir not found: {args.segments_dir}")
    if not resolved_prompt_path.exists():
        raise FileNotFoundError(f"prompt not found: {resolved_prompt_path}")

    print(f"[Init] temporal_mode={args.temporal_mode}")
    run_pipeline(
        segments_dir=args.segments_dir,
        prompt_path=resolved_prompt_path,
        few_shot_path=resolved_few_shot_path,
        out_dir=resolved_out_dir,
        api_model=args.api_model,
        max_new_tokens=args.max_new_tokens,
        max_segments=args.max_segments,
        sleep_s=args.sleep_s,
        progress_every=args.progress_every,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
