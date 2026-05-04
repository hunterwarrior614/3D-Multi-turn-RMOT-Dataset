import os
import json
import argparse
from tqdm import tqdm
from openai import OpenAI

MODEL_NAME = "qwen3.5-plus"
OUTPUT_ATTR_ROOT = "./output_attribution"
OUTPUT_TEXT_ROOT = "./output_text_description"

PROMPT_TEXT = """
You are given a JSON attribute table describing a single object in an autonomous driving scene.
Convert the attributes into a concise, natural English description as a noun phrase.
Do not use copula verbs like "is/are" or full sentences. Use a leading article and commas.
If some attributes are unknown, omit them rather than stating \"unknown\".
Do not add information that is not supported by the attributes.
Return only the description text, without any extra commentary.

Examples:
- "A white van, moving forward in the middle of the road."
- "A male adult wearing a plaid jacket and light-colored pants, carrying a bag, cycling forward near the curb."

Attributes JSON:
"""

client = OpenAI(
    api_key="sk-50d57ebca0fe45c29c5e6591fcb93bfd",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)


def load_attributes(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_prompt(attributes):
    attributes_json = json.dumps(attributes, ensure_ascii=True, indent=2)
    return f"{PROMPT_TEXT}{attributes_json}\n"


def generate_description(attributes):
    prompt = build_prompt(attributes)
    messages = [{"role": "user", "content": prompt}]

    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        extra_body={"enable_thinking":False},
    )

    output_text = completion.choices[0].message.content or ""
    return output_text.strip()


def get_sequence_list(args):
    if "all" in args.seqs:
        if not os.path.exists(OUTPUT_ATTR_ROOT):
            raise FileNotFoundError(f"Output attribution root not found: {OUTPUT_ATTR_ROOT}")
        seq_dirs = [
            d for d in os.listdir(OUTPUT_ATTR_ROOT)
            if os.path.isdir(os.path.join(OUTPUT_ATTR_ROOT, d)) and d.isdigit()
        ]
        return sorted([int(d) for d in seq_dirs])

    seq_list = []
    for s in args.seqs:
        try:
            seq_list.append(int(s))
        except ValueError:
            print(f"Warning: Skipping invalid sequence '{s}'")
    return seq_list


def process_sequence(seq):
    seq_dir = os.path.join(OUTPUT_ATTR_ROOT, f"{seq:04d}")
    if not os.path.exists(seq_dir):
        print(f"Skipping missing sequence directory: {seq_dir}")
        return

    os.makedirs(OUTPUT_TEXT_ROOT, exist_ok=True)
    out_path = os.path.join(OUTPUT_TEXT_ROOT, f"{seq:04d}.txt")

    json_files = [
        f for f in os.listdir(seq_dir)
        if f.endswith(".json") and os.path.isfile(os.path.join(seq_dir, f))
    ]
    json_files.sort(key=lambda name: int(os.path.splitext(name)[0]))

    with open(out_path, "w", encoding="utf-8") as out_f:
        for json_file in tqdm(json_files, desc=f"Generating text for Seq {seq}"):
            json_path = os.path.join(seq_dir, json_file)
            obj_id = os.path.splitext(json_file)[0]

            try:
                attributes = load_attributes(json_path)
            except Exception as e:
                print(f"Failed to read {json_path}: {e}")
                continue

            if isinstance(attributes, dict) and "error" in attributes:
                print(f"Skipping {json_path} due to error field")
                continue

            try:
                description = generate_description(attributes)
            except Exception as e:
                print(f"Failed to generate description for {json_path}: {e}")
                continue

            out_f.write(f"{obj_id} {description}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Generate natural language descriptions from attribute JSON files."
    )
    parser.add_argument(
        "seqs",
        metavar="S",
        type=str,
        nargs="+",
        help="Sequence numbers to process (e.g., 1 2 3 or 'all')",
    )
    args = parser.parse_args()

    seq_list = get_sequence_list(args)
    for seq in seq_list:
        process_sequence(seq)


if __name__ == "__main__":
    main()
