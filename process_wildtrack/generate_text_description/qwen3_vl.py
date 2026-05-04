import os
import glob
import base64
from openai import OpenAI
from tqdm import tqdm

MODEL_NAME = os.getenv("QWEN_VL_MODEL", "qwen3-vl-plus")
API_KEY = "sk-50d57ebca0fe45c29c5e6591fcb93bfd"
BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

if not API_KEY:
    raise RuntimeError("Missing DASHSCOPE_API_KEY environment variable.")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

PROMPT_TEXT = """
You are given multiple masked images that depict the same person captured by different cameras and times.
Write a concise, refined English description of the person, focusing on visible gender, clothing, and carried items.
Omit any attributes that are not clearly visible. Do not state what is unknown or missing.
Do not mention camera names, frame indices, or dataset details.
Output only the description text as a single phrase or sentence.
"""


def select_image_paths(image_paths, max_images=6):
    if len(image_paths) <= max_images:
        return image_paths
    step = max(1, len(image_paths) // max_images)
    return image_paths[::step][:max_images]


def image_to_data_url(image_path):
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def process_sequence(seq):
    image_folder = f"./selected_masked_frames/images/{seq:04d}"
    output_folder = "./output_text_description"
    os.makedirs(output_folder, exist_ok=True)
    out_path = os.path.join(output_folder, f"{seq:04d}.txt")

    if not os.path.exists(image_folder):
        print(f"Input folder not found: {image_folder}")
        return

    object_ids = sorted(
        [d for d in os.listdir(image_folder) if os.path.isdir(os.path.join(image_folder, d))]
    )

    with open(out_path, "w", encoding="utf-8") as out_f:
        for object_id in tqdm(object_ids, desc=f"Generating text for Seq {seq}"):
            object_dir = os.path.join(image_folder, object_id)
            image_paths = sorted(glob.glob(os.path.join(object_dir, "*.jpg")))
            if not image_paths:
                continue

            image_paths = select_image_paths(image_paths, max_images=6)
            content_list = []
            for image_path in image_paths:
                content_list.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": image_to_data_url(image_path)},
                    }
                )
            content_list.append({"type": "text", "text": PROMPT_TEXT})

            messages = [{"role": "user", "content": content_list}]

            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
            )

            output_text = completion.choices[0].message.content or ""
            description = output_text.strip()
            if not description:
                description = "unknown"

            out_f.write(f"{object_id} {description}\n")
