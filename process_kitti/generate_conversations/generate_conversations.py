import argparse
import base64
import json
import os
import random
import re
import time
from typing import Dict, List, Tuple

from openai import OpenAI


API_MODEL = "qwen3-max"
API_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
KITTI_FPS = 10.0
IMAGE_ROOT = "/mnt/datasets/djy/KITTI/data_tracking_image_2/training/image_02"
LABEL_ROOT = "/mnt/datasets/djy/KITTI/label_world_camera0_frame"
DESC_ROOT = "/home/djy/feng/process_kitti/generate_text_description/output_text_description"
EGO_POSE_ROOT = "/mnt/datasets/djy/KITTI/camera0_world_pose/training"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPT_PATHS = {
	"short": os.path.join(SCRIPT_DIR, "prompt-short.md"),
	"long": os.path.join(SCRIPT_DIR, "prompt-long.md"),
}
FEW_SHOT_PATHS = {
	"short": os.path.join(SCRIPT_DIR, "few-shot-short.json"),
	"long": os.path.join(SCRIPT_DIR, "few-shot-long.json"),
}
OUTPUT_ROOTS = {
	"short": os.path.join(SCRIPT_DIR, "output_conversations_short"),
	"long": os.path.join(SCRIPT_DIR, "output_conversations_long"),
}


def select_keyframes(
	image_paths: List[str],
	num_keyframes: int,
) -> List[str]:
	if not image_paths or num_keyframes <= 0:
		return []

	target_count = min(num_keyframes, len(image_paths))
	if target_count == 1:
		return [image_paths[len(image_paths) // 2]]

	indices = [
		int(round(i * (len(image_paths) - 1) / (target_count - 1)))
		for i in range(target_count)
	]
	return [image_paths[i] for i in indices]


def read_prompt_text(prompt_path: str) -> str:
	with open(prompt_path, "r", encoding="utf-8") as f:
		return f.read().strip()


def load_few_shot_examples(few_shot_path: str) -> List[str]:
	if not os.path.exists(few_shot_path):
		return []
	with open(few_shot_path, "r", encoding="utf-8") as f:
		data = json.load(f)
	if isinstance(data, list):
		return [item["content"] for item in data if isinstance(item, dict) and "content" in item]
	return []


def resolve_mode_paths(
	temporal_mode: str,
	prompt_path: str,
	few_shot_path: str,
) -> Tuple[str, str]:
	resolved_prompt = prompt_path or PROMPT_PATHS[temporal_mode]
	resolved_few_shot = few_shot_path or FEW_SHOT_PATHS[temporal_mode]
	return resolved_prompt, resolved_few_shot


def inject_few_shots(prompt_text: str, examples: List[str]) -> str:
	if not examples:
		return prompt_text

	block = "\n\n".join(examples)
	marker = "Here are some few shot examples for you to learn."
	tail_marker = "Now, generate a multi‑turn conversation in JSON format based on the provided visual frames and JSON data."
	return f"{prompt_text}\n\n{marker}\n\n{block}\n\n{tail_marker}"


def encode_image_to_data_url(image_path: str) -> str:
	ext = os.path.splitext(image_path)[1].lower()
	mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else "image/png"
	with open(image_path, "rb") as f:
		data = base64.b64encode(f.read()).decode("ascii")
	return f"data:{mime};base64,{data}"


def load_descriptions(seq: int) -> Dict[int, str]:
	desc_path = os.path.join(DESC_ROOT, f"{seq:04d}.txt")
	if not os.path.exists(desc_path):
		raise FileNotFoundError(
			f"Missing description file: {desc_path}."
		)

	descriptions: Dict[int, str] = {}
	with open(desc_path, "r", encoding="utf-8") as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			parts = line.split(maxsplit=1)
			if len(parts) != 2:
				continue
			obj_id = int(parts[0])
			descriptions[obj_id] = parts[1].strip()
	return descriptions


def load_labels(seq: int) -> Dict[int, List[Dict[str, float]]]:
	label_path = os.path.join(LABEL_ROOT, f"{seq:04d}.txt")
	if not os.path.exists(label_path):
		raise FileNotFoundError(f"Missing label file: {label_path}")

	frames: Dict[int, List[Dict[str, float]]] = {}
	with open(label_path, "r", encoding="utf-8") as f:
		for line in f:
			parts = line.strip().split()
			if len(parts) < 10:
				continue
			frame_idx = int(parts[0])
			obj_id = int(parts[1])
			category = parts[2]
			height = float(parts[3])
			width = float(parts[4])
			length = float(parts[5])
			x = float(parts[6])
			y = float(parts[7])
			z = float(parts[8])
			yaw = float(parts[9])
			frames.setdefault(frame_idx, []).append(
				{
					"id": obj_id,
					"category": category,
					"height": height,
					"width": width,
					"length": length,
					"x": x,
					"y": y,
					"z": z,
					"yaw": yaw,
				}
			)
	return frames


def load_ego_pose(seq: int) -> Dict[int, Dict[str, float]]:
	pose_path = os.path.join(EGO_POSE_ROOT, f"{seq:04d}.txt")
	if not os.path.exists(pose_path):
		raise FileNotFoundError(f"Missing ego pose file: {pose_path}")

	poses: Dict[int, Dict[str, float]] = {}
	with open(pose_path, "r", encoding="utf-8") as f:
		for line in f:
			parts = line.strip().split()
			if len(parts) < 7:
				continue
			frame_idx = int(parts[0])
			poses[frame_idx] = {
				"x": float(parts[1]),
				"y": float(parts[2]),
				"z": float(parts[3]),
				"roll": float(parts[4]),
				"pitch": float(parts[5]),
				"yaw": float(parts[6]),
			}
	return poses


def list_frame_paths(seq: int) -> List[str]:
	image_dir = os.path.join(IMAGE_ROOT, f"{seq:04d}")
	if not os.path.exists(image_dir):
		raise FileNotFoundError(f"Missing image directory: {image_dir}")
	image_files = sorted(
		[
			os.path.join(image_dir, name)
			for name in os.listdir(image_dir)
			if name.lower().endswith((".png", ".jpg", ".jpeg"))
		]
	)
	return image_files


def build_clip_json(
	start: int,
	clip_len: int,
	labels_by_frame: Dict[int, List[Dict[str, float]]],
	descriptions: Dict[int, str],
	ego_pose_by_frame: Dict[int, Dict[str, float]],
) -> Dict[str, object]:
	def round3(value: float) -> float:
		return round(value, 3)

	end = start + clip_len - 1
	objects: Dict[int, Dict[str, object]] = {}

	for frame_idx in range(start, end + 1):
		for record in labels_by_frame.get(frame_idx, []):
			obj_id = int(record["id"])
			description = descriptions.get(obj_id)
			if not description:
				continue
			obj = objects.get(obj_id)
			if obj is None:
				obj = {
					"id": obj_id,
					"category": record["category"],
					"description": description,
					"dimensions": {
						"width": round3(record["width"]),
						"height": round3(record["height"]),
						"length": round3(record["length"]),
					},
					"trajectory": [],
				}
				objects[obj_id] = obj

			obj["trajectory"].append(
				{
					"time": round3((frame_idx - start) / KITTI_FPS),
					"x": round3(record["x"]),
					"y": round3(record["y"]),
					"z": round3(record["z"]),
					"yaw": round3(record["yaw"]),
				}
			)

	ego_pose = []
	for frame_idx in range(start, end + 1):
		pose = ego_pose_by_frame.get(frame_idx)
		if pose is None:
			continue
		ego_pose.append(
			{
				"time": round3((frame_idx - start) / KITTI_FPS),
				"x": round3(pose["x"]),
				"y": round3(pose["y"]),
				"z": round3(pose["z"]),
				"roll": round3(pose["roll"]),
				"pitch": round3(pose["pitch"]),
				"yaw": round3(pose["yaw"]),
			}
		)

	return {
		"world_coordinate_system": {
			"x": "right",
			"y": "down",
			"z": "forward (direction of travel)",
			"yaw": "rotation around y-axis (positive = clockwise from above)",
		},
		"total_frames": clip_len,
		"objects": [objects[key] for key in sorted(objects.keys())],
		"ego_pose": ego_pose,
	}


def build_messages(prompt_text: str, json_data: Dict[str, object], image_paths: List[str]):
	content = []
	for path in image_paths:
		content.append(
			{
				"type": "image_url",
				"image_url": {"url": encode_image_to_data_url(path)},
			}
		)
	json_str = json.dumps(json_data, ensure_ascii=True, indent=2)
	content.append({"type": "text", "text": f"{json_str}\n"})
	return [{"role": "system", "content": prompt_text}, {"role": "user", "content": content}]


def generate_conversation(
	client: OpenAI,
	model_name: str,
	messages: List[Dict[str, object]],
	max_new_tokens: int,
) -> Tuple[str, Dict[str, int]]:
	completion = client.chat.completions.create(
		model=model_name,
		messages=messages,
		# max_tokens=max_new_tokens,
		extra_body={"enable_thinking":False},
	)
	usage = completion.usage
	usage_info = {
		"prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
		"completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
		"total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
	}
	raw_text = completion.choices[0].message.content.strip()
	# return strip_code_fences(raw_text)
	return raw_text, usage_info


def format_token_k(tokens: int) -> str:
	return f"{tokens / 1000:.2f}K"


def strip_code_fences(text: str) -> str:
	"""Remove surrounding Markdown code fences if present."""
	trimmed = text.strip()
	if trimmed.startswith("```"):
		lines = trimmed.splitlines()
		if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
			return "\n".join(lines[1:-1]).strip()
	# Also handle cases with language tag and trailing fences in same string.
	trimmed = re.sub(r"\A```[a-zA-Z0-9_-]*\s*\n", "", trimmed)
	trimmed = re.sub(r"\n```\s*\Z", "", trimmed)
	return trimmed


def ensure_output_dir(seq: int, temporal_mode: str) -> str:
	output_root = OUTPUT_ROOTS[temporal_mode]
	output_dir = os.path.join(output_root, f"{seq:04d}")
	os.makedirs(output_dir, exist_ok=True)
	return output_dir


def run_pipeline(
	seq: int,
	stride: int,
	clip_len: int,
	num_keyframes: int,
	max_new_tokens: int,
	api_model: str,
	skip_existing: bool,
	temporal_mode: str,
	prompt_path: str,
	few_shot_path: str,
) -> Dict[str, int]:
	print(f"[Init] seq={seq:04d} stride={stride} clip_len={clip_len}")
	print(f"[Init] temporal_mode={temporal_mode}")
	print("[Init] Loading prompt and metadata...")
	resolved_prompt_path, resolved_few_shot_path = resolve_mode_paths(
		temporal_mode=temporal_mode,
		prompt_path=prompt_path,
		few_shot_path=few_shot_path,
	)
	if not os.path.exists(resolved_prompt_path):
		raise FileNotFoundError(f"Missing prompt file: {resolved_prompt_path}")
	base_prompt_text = read_prompt_text(resolved_prompt_path)
	few_shot_examples = load_few_shot_examples(resolved_few_shot_path)
	descriptions = load_descriptions(seq)
	labels_by_frame = load_labels(seq)
	ego_pose_by_frame = load_ego_pose(seq)
	frame_paths = list_frame_paths(seq)
	print(f"[Init] prompt: {resolved_prompt_path}")
	print(f"[Init] few-shot: {resolved_few_shot_path}")
	print(
		"[Init] Loaded prompt, descriptions, labels, ego pose, and frames: "
		f"{len(frame_paths)} frames"
	)

	if clip_len <= 0 or stride <= 0:
		raise ValueError("clip_len and stride must be positive.")
	if len(frame_paths) < clip_len:
		raise ValueError("Not enough frames for the requested clip length.")

	# api_key = os.environ.get("DASHSCOPE_API_KEY")
	api_key="sk-50d57ebca0fe45c29c5e6591fcb93bfd"
	if not api_key:
		raise ValueError("Missing DASHSCOPE_API_KEY or QWEN_API_KEY for API access.")
	print("[Init] Initializing Qwen API client...")
	client = OpenAI(api_key=api_key, base_url=API_BASE_URL)
	print("[Init] API client ready.")

	output_dir = ensure_output_dir(seq, temporal_mode)
	print(f"[Init] Output directory: {output_dir}")
	token_totals = {
		"prompt_tokens": 0,
		"completion_tokens": 0,
		"total_tokens": 0,
	}
	processed_clips = 0
	skipped_clips = 0
	for start in range(0, len(frame_paths) - clip_len + 1, stride):
		end = start + clip_len - 1
		clip_dir = os.path.join(output_dir, f"{start:06d}-{end:06d}")
		out_name = "output_conversations.json"
		out_path = os.path.join(clip_dir, out_name)

		if skip_existing and os.path.exists(out_path):
			skipped_clips += 1
			print("=" * 60)
			print(f"[Clip] Start={start} End={end}")
			print(f"[Clip] Output exists, skipping: {out_path}")
			continue

		print("=" * 60)
		print(f"[Clip] Start={start} End={end}")
		clip_paths = frame_paths[start : start + clip_len]
		keyframes = select_keyframes(
			clip_paths,
			num_keyframes=num_keyframes,
		)
		if not keyframes:
			print("[Clip] No keyframes selected, skipping.")
			continue
		print(f"[Clip] Keyframes selected: {len(keyframes)}")

		prompt_text = base_prompt_text
		if few_shot_examples:
			chosen_examples = random.sample(
				few_shot_examples, k=min(2, len(few_shot_examples))
			)
			prompt_text = inject_few_shots(base_prompt_text, chosen_examples)
			print("[Clip] Few-shot examples selected.")

		json_data = build_clip_json(
			start, clip_len, labels_by_frame, descriptions, ego_pose_by_frame
		)
		path_to_idx = {path: idx for idx, path in enumerate(clip_paths)}
		keyframe_indices = [
			start + path_to_idx[path] for path in keyframes if path in path_to_idx
		]
		print(f"[Clip] Keyframe indices: {keyframe_indices}")
		prompt_payload = f"{prompt_text}\n"
		messages = build_messages(prompt_text, json_data, keyframes)
		print("[Clip] Running generation...")
		gen_start = time.perf_counter()
		conversation, usage = generate_conversation(
			client, api_model, messages, max_new_tokens=max_new_tokens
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
		processed_clips += 1

		os.makedirs(clip_dir, exist_ok=True)
		with open(out_path, "w", encoding="utf-8") as f:
			f.write(conversation)

		json_out_path = os.path.join(clip_dir, f"input_data.json")
		with open(json_out_path, "w", encoding="utf-8") as f:
			json.dump(json_data, f, ensure_ascii=True, indent=2)

		prompt_out_path = os.path.join(clip_dir, f"input_prompt.txt")
		with open(prompt_out_path, "w", encoding="utf-8") as f:
			f.write(prompt_payload)

		keyframe_out_path = os.path.join(
			clip_dir, f"input_keyframes.txt"
		)
		with open(keyframe_out_path, "w", encoding="utf-8") as f:
			f.write(" ".join(str(idx) for idx in keyframe_indices))
		print(
			"[Clip] Saved: "
			f"{out_name}, input_data.json, "
			f"input_keyframes.txt, "
			f"input_prompt.txt"
		)

	print("=" * 60)
	print(
		f"[Summary][seq={seq:04d}] clips={processed_clips} skipped={skipped_clips} "
		f"prompt={format_token_k(token_totals['prompt_tokens'])} "
		f"completion={format_token_k(token_totals['completion_tokens'])} "
		f"total={format_token_k(token_totals['total_tokens'])}"
	)
	return token_totals


def main():
	parser = argparse.ArgumentParser(description="Generate multi-turn conversations.")
	parser.add_argument(
		"--seq",
		type=int,
		nargs="+",
		required=True,
		help="One or more sequence numbers, e.g. --seq 0 1 2.",
	)
	parser.add_argument("--stride", type=int, default=24, help="Sliding window step.")
	parser.add_argument("--clip_len", type=int, default=32, help="Clip length.")
	parser.add_argument(
		"--num-keyframes",
		"--num_keyframes",
		dest="num_keyframes",
		type=int,
		default=4,
		help="Number of uniformly sampled keyframes per clip.",
	)
	parser.add_argument(
		"--max_new_tokens", type=int, default=65536, help="Max tokens for generation."
	)
	parser.add_argument(
		"--api_model", type=str, default=API_MODEL, help="Qwen API model name."
	)
	parser.add_argument(
		"--temporal-mode",
		type=str,
		choices=["short", "long"],
		default="short",
		help="Temporal mode that selects mode-specific prompt/few-shot files.",
	)
	parser.add_argument(
		"--prompt-path",
		type=str,
		default="",
		help="Optional override for prompt file path. If omitted, uses mode default.",
	)
	parser.add_argument(
		"--few-shot-path",
		type=str,
		default="",
		help="Optional override for few-shot JSON path. If omitted, uses mode default.",
	)
	parser.add_argument(
		"--skip-existing",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="Skip clips that already have output_conversations.json (default: enabled).",
	)
	args = parser.parse_args()

	overall_token_totals = {
		"prompt_tokens": 0,
		"completion_tokens": 0,
		"total_tokens": 0,
	}
	for seq in args.seq:
		seq_totals = run_pipeline(
			seq=seq,
			stride=args.stride,
			clip_len=args.clip_len,
			num_keyframes=args.num_keyframes,
			max_new_tokens=args.max_new_tokens,
			api_model=args.api_model,
			skip_existing=args.skip_existing,
			temporal_mode=args.temporal_mode,
			prompt_path=args.prompt_path,
			few_shot_path=args.few_shot_path,
		)
		overall_token_totals["prompt_tokens"] += seq_totals["prompt_tokens"]
		overall_token_totals["completion_tokens"] += seq_totals["completion_tokens"]
		overall_token_totals["total_tokens"] += seq_totals["total_tokens"]

	print("=" * 60)
	print(
		"[Summary][all_seq] "
		f"prompt={format_token_k(overall_token_totals['prompt_tokens'])} "
		f"completion={format_token_k(overall_token_totals['completion_tokens'])} "
		f"total={format_token_k(overall_token_totals['total_tokens'])}"
	)


if __name__ == "__main__":
	main()
