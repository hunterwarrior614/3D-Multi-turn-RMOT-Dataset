#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

from openai import OpenAI


def parse_time_str(raw: str) -> float:
    if raw is None:
        raise ValueError("Missing time string")
    text = raw.strip()
    if text.endswith("s"):
        text = text[:-1]
    text = text.replace(",", "")
    return float(text)


def read_ps_times(ps_xml: Path) -> list[tuple[float, str]]:
    tree = ET.parse(ps_xml)
    root = tree.getroot()
    times: list[tuple[float, str]] = []
    for frame in root.findall(".//frame"):
        time_el = frame.find("time")
        if time_el is None or not time_el.text:
            continue
        raw = time_el.text.strip()
        times.append((parse_time_str(raw), raw))
    times.sort(key=lambda x: x[0])
    return times


def _clean_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def read_events(events_paths: list[Path]) -> list[dict]:
    events: list[dict] = []
    for path in events_paths:
        tree = ET.parse(path)
        root = tree.getroot()
        for period in root.findall(".//Ball-possession-period"):
            period_start_raw = period.attrib.get("Start-time")
            period_end_raw = period.attrib.get("End-time")
            period_start = parse_time_str(period_start_raw) if period_start_raw else None
            period_end = parse_time_str(period_end_raw) if period_end_raw else None

            for clock_event in period.findall("Clock-event"):
                start_raw = clock_event.attrib.get("Start-time")
                end_raw = clock_event.attrib.get("End-time")
                if not start_raw or not end_raw:
                    continue

                event_tags = []
                for child in list(clock_event):
                    event_tags.append(
                        {
                            "type": _clean_tag(child.tag),
                            "attrs": dict(child.attrib),
                        }
                    )

                event = {
                    "start_time": parse_time_str(start_raw),
                    "end_time": parse_time_str(end_raw),
                    "start_time_raw": start_raw,
                    "end_time_raw": end_raw,
                    "timestamp_raw": clock_event.attrib.get("Timestamp"),
                    "attrs": dict(clock_event.attrib),
                    "event_tags": event_tags,
                    "period_start_time": period_start,
                    "period_end_time": period_end,
                    "period_start_time_raw": period_start_raw,
                    "period_end_time_raw": period_end_raw,
                    "source": str(path.name),
                }
                events.append(event)

    events.sort(key=lambda x: x["start_time"])
    return events


def map_events_to_times(times: list[tuple[float, str]], events: list[dict]):
    mapped = []
    active: list[dict] = []
    idx = 0
    for ts, raw in times:
        while idx < len(events) and events[idx]["start_time"] <= ts:
            active.append(events[idx])
            idx += 1
        if active:
            active = [ev for ev in active if ev["end_time"] >= ts]
        mapped.append((ts, raw, list(active)))
    return mapped


def build_prompt(record: dict) -> list[dict]:
    events = record.get("events", [])
    if not events:
        return [
            {
                "role": "system",
                "content": "You are a sports analyst. Write concise English descriptions.",
            },
            {
                "role": "user",
                "content": (
                    "This timestamp has no events. Output JSON with the key "
                    "'event_text' and value 'No event'."
                ),
            },
        ]

    payload = {
        "timestamp": record.get("timestamp_raw"),
        "event_count": record.get("event_count"),
        "events": events,
    }

    return [
        {
            "role": "system",
            "content": (
                "You are a sports analyst. Convert structured basketball event data into "
                "natural English. Keep it factual and concise, 1-2 sentences."
            ),
        },
        {
            "role": "user",
            "content": (
                "Given the JSON event data below, generate a short English description of "
                "what is happening at this timestamp. Return only a JSON object with the "
                "key 'event_text'.\n\n"
                f"Event data: {json.dumps(payload, ensure_ascii=True)}"
            ),
        },
    ]


def call_qwen(client: OpenAI, model: str, record: dict) -> str:
    messages = build_prompt(record)
    response = client.chat.completions.create(
        model=model, messages=messages, extra_body={"enable_thinking": False}
    )
    content = response.choices[0].message.content or ""
    content = content.strip()
    try:
        parsed = json.loads(content)
        return str(parsed.get("event_text", "")).strip()
    except json.JSONDecodeError:
        return content


def build_llm_records(
    mapped: list[tuple[float, str, list[dict]]],
    only_with_events: bool,
    max_items: int,
) -> list[dict]:
    records: list[dict] = []
    for idx, (ts, raw, active) in enumerate(mapped):
        if only_with_events and not active:
            continue
        records.append(
            {
                "frame": idx,
                "timestamp": ts,
                "timestamp_raw": raw,
                "event_count": len(active),
                "events": active,
            }
        )
        if max_items and len(records) >= max_items:
            break
    return records


def format_progress(done: int, total: int, start_time: float) -> str:
    elapsed = time.monotonic() - start_time
    rate = done / elapsed if elapsed > 0 else 0.0
    remaining = (total - done) / rate if rate > 0 else 0.0
    pct = (done / total * 100.0) if total else 100.0
    return (
        f"progress {done}/{total} ({pct:.1f}%) "
        f"elapsed={elapsed:.1f}s eta={remaining:.1f}s"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Map APIDIS ps timestamps to annotated game events."
    )
    parser.add_argument(
        "--ps-xml",
        type=Path,
        default=Path(
            "/mnt/datasets/djy/APIDIS/apidis-metadata/ps/"
            "camera1-ps_20080409T164700Z.objects.xml"
        ),
        help="Objects XML with per-frame ps timestamps.",
    )
    parser.add_argument(
        "--events-dir",
        type=Path,
        default=Path("/mnt/datasets/djy/APIDIS/apidis-metadata/all/metadata"),
        help="Directory containing Quarter*.events.xml files.",
    )
    parser.add_argument(
        "--events-glob",
        type=str,
        default="*Quarter*.events.xml",
        help="Glob for event XML files within events-dir.",
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=Path(
            "/mnt/datasets/djy/APIDIS/apidis-metadata/ps_events_by_timestamp.jsonl"
        ),
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--only-with-events",
        action="store_true",
        help="Only write timestamps that have at least one event.",
    )
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Also generate natural-language descriptions with Qwen API.",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="qwen3-max",
        help="Qwen model name, e.g. qwen-plus or qwen-max.",
    )
    parser.add_argument(
        "--llm-sleep",
        type=float,
        default=0.3,
        help="Sleep seconds between LLM calls to avoid throttling.",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=0,
        help="Limit number of timestamps for LLM generation (0 = no limit).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="Print progress every N LLM items.",
    )
    args = parser.parse_args()

    if not args.ps_xml.exists():
        raise FileNotFoundError(f"ps xml not found: {args.ps_xml}")
    if not args.events_dir.exists():
        raise FileNotFoundError(f"events dir not found: {args.events_dir}")

    event_files = sorted(args.events_dir.glob(args.events_glob))
    if not event_files:
        raise FileNotFoundError(
            f"No event xml files found in {args.events_dir} with {args.events_glob}"
        )

    ps_times = read_ps_times(args.ps_xml)
    events = read_events(event_files)
    mapped = map_events_to_times(ps_times, events)

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.with_llm:
        with args.out_path.open("w", encoding="utf-8") as f:
            for idx, (ts, raw, active) in enumerate(mapped):
                if args.only_with_events and not active:
                    continue
                record = {
                    "frame": idx,
                    "timestamp": ts,
                    "timestamp_raw": raw,
                    "event_count": len(active),
                    "events": active,
                }
                f.write(json.dumps(record, ensure_ascii=True) + "\n")
        return

    api_key = "sk-50d57ebca0fe45c29c5e6591fcb93bfd"
    if not api_key:
        raise RuntimeError(
            "QWEN_API_KEY is not set. Export your API key before running with --with-llm."
        )

    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    written = 0
    llm_records = build_llm_records(
        mapped, args.only_with_events, args.max_items
    )
    total = len(llm_records)
    if total == 0:
        return

    start_time = time.monotonic()
    with args.out_path.open("w", encoding="utf-8") as f:
        for record in llm_records:
            event_text = call_qwen(client, args.llm_model, record)
            out_record = dict(record)
            out_record["event_text"] = event_text
            f.write(json.dumps(out_record, ensure_ascii=True) + "\n")
            written += 1
            if args.progress_every > 0 and (
                written % args.progress_every == 0 or written == total
            ):
                print(format_progress(written, total, start_time), flush=True)
            if args.llm_sleep > 0:
                time.sleep(args.llm_sleep)


if __name__ == "__main__":
    main()
