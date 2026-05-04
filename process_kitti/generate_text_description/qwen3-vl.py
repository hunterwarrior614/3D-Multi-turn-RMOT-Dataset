import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '0,1' # Moved to pipeline control

import glob
from transformers import AutoModelForImageTextToText, AutoProcessor
from tqdm import tqdm
import json

def extract_json(text):
    # 去除可能的 BOM 和首尾空白
    text = text.strip().lstrip('\ufeff').rstrip('\ufeff')
    # 尝试直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # 如果失败，尝试提取第一个 '{' 到最后一个 '}' 之间的内容（对象）
        start = text.find('{')
        end = text.rfind('}') + 1
        if start != -1 and end > start:
            json_str = text[start:end]
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                # 如果对象失败，尝试提取数组
                start = text.find('[')
                end = text.rfind(']') + 1
                if start != -1 and end > start:
                    json_str = text[start:end]
                    return json.loads(json_str)
        raise  # 全部失败则重新抛出异常

# 模型路径
model_path = '/mnt/datasets/djy/Qwen/Qwen3-VL-8B-Instruct'

# 加载模型和处理器
model = AutoModelForImageTextToText.from_pretrained(
    model_path, dtype="auto", device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_path)

# 定义提示词（如上所述）
prompt_text = """
You are given multiple images that depict a single object in an autonomous driving scene (from datasets like KITTI or nuScenes). Your task is to identify the object's type and extract its attributes according to the following specifications. Output a JSON object containing all relevant attributes. If any attribute value cannot be determined from the images, use "unknown" for string fields, and an empty list [] for list fields. Use only English.

An optional dataset class label may be provided (e.g., Car, Pedestrian, Cyclist). Use it as a strong hint to determine the object type and attributes, but rely on the images if there is any obvious conflict.

The object can be one of the following types: Human, Animal, Vehicle, or Object. For each type, the required attributes are:

- Human:
  {
    "subject_type": "Human",
    "clothing": "description of clothing color, type, accessories (e.g., 'red jacket and blue jeans', 'person wearing helmet', or 'unknown')",
    "carried_objects": ["item1", "item2"],  // list of visible carried/handheld items, e.g., ['backpack', 'umbrella', 'yellow shoulder bag']; if none or unknown use []
    "gender_age": "male/female/child/adult, or 'unknown'",
    "actions": ["action1", "action2"],  // e.g., 'walking', 'standing', 'running', 'cylcing', 'waiting at crosswalk'
    "scene_interaction": "e.g., 'crossing street', 'standing on sidewalk', 'near parked car', or 'unknown'",
    "spatial_position": "e.g., 'left side of image', 'center of road', 'near curb', or 'unknown'"
  }

- Animal:
  {
    "subject_type": "Animal",
    "species": "species name (e.g., 'dog', 'cat'), or 'unknown'",
    "appearance_features": "color, body shape, local features (e.g., 'brown fur, long tail'), or 'unknown'",
    "actions": ["action1", "action2"],  // e.g., 'standing', 'walking', 'lying down'
    "habitat_scene": "indoor/grassland/water area/road/etc., or 'unknown'"
  }

- Vehicle:
  {
    "subject_type": "Vehicle",
    "appearance_features": "color, type of vehicle, and any visible details (e.g., 'red car', 'white truck with trailer', 'black bicycle', 'silver sedan with roof rack'), or 'unknown'",
    "motion_state": "e.g., parking/moving foward/turning, or 'unknown'"
    "spatial_position": "e.g., 'left side of road', 'near curb', or 'unknown'"
  }

- Object:
  {
    "subject_type": "Object",
    "category": "category name (e.g., 'traffic light', 'road sign', 'construction cone', 'trash can'), or 'unknown'",
    "appearance_features": "color, material, brand (e.g., 'red and white traffic cone', 'green metal street sign'), or 'unknown'",
    "status": "static/rolling/hand-held, or e.g., 'standing upright', 'lying on ground', 'mounted on pole'"
  }

Important: 
- The images contain one main object. If there are multiple objects, focus on the most prominent one.
- Output only the JSON object, no additional text or explanation.
- Ensure all fields listed above are present in the output, with values as described.
- For list fields (hand_held_objects, actions), use an empty list [] if the object has no such items or if unknown.
- For string fields, use "unknown" if the value cannot be determined.
"""

def load_obj_class_map(seq):
    record_path = f"./selected_masked_frames/records/record_{seq:04d}.txt"
    if not os.path.exists(record_path):
        return {}

    obj_class_map = {}
    with open(record_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            obj_id = parts[0]
            if len(parts) >= 3 and not parts[1].isdigit():
                obj_class_map[obj_id] = parts[1]
            else:
                obj_class_map[obj_id] = "unknown"
    return obj_class_map

def process_sequence(seq):
    # 图片文件夹路径
    image_folder = f"./selected_masked_frames/images/{seq:04d}"  # 修改为实际路径
    output_folder = f"./output_attribution/{seq:04d}"  # 存放结果 JSON 的文件夹
    os.makedirs(output_folder, exist_ok=True)

    obj_class_map = load_obj_class_map(seq)
    
    # 检查输入文件夹是否存在
    if not os.path.exists(image_folder):
        print(f"Input folder not found: {image_folder}")
        return

    # 获取所有物体文件夹（object_id）
    object_ids = sorted([d for d in os.listdir(image_folder) if os.path.isdir(os.path.join(image_folder, d))])

    for object_id in tqdm(object_ids, desc=f"Generating attribution for Seq {seq}"):
        object_dir = os.path.join(image_folder, object_id)
        # 获取该物体下的所有图片文件
        current_image_paths = sorted(glob.glob(os.path.join(object_dir, "*.jpg")))
        
        if not current_image_paths:
            # 如果该文件夹下没有图片，就跳过
            continue

        # 构建消息：先把所有图片放进去，最后放 Prompt
        content_list = []
        for img_p in current_image_paths:
            content_list.append({"type": "image", "image": img_p})
        obj_class = obj_class_map.get(object_id, "unknown")
        content_list.append({"type": "text", "text": f"Dataset class label: {obj_class}."})
        content_list.append({"type": "text", "text": prompt_text})

        messages = [
            {
                "role": "user",
                "content": content_list,
            }
        ]
        
        # 预处理
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = inputs.to(model.device)
        
        # 生成
        generated_ids = model.generate(**inputs, max_new_tokens=1024)  # 可根据需要调整 token 数
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        
        # print("Raw output:", output_text)
        
        # 尝试从输出中提取 JSON 数组
        # 模型可能输出额外的说明，我们寻找第一个 '[' 和最后一个 ']'
        try:
            data = extract_json(output_text)
        except json.JSONDecodeError as e:
            print(f"Failed to parse JSON for {object_id}: {e}")
            data = {"error": "Failed to parse JSON", "raw_output": output_text}
        
        # 保存结果为独立的 JSON 文件（以物体ID命名）
        out_path = os.path.join(output_folder, f"{object_id}.json")
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        # print(f"Saved to {out_path}\n")