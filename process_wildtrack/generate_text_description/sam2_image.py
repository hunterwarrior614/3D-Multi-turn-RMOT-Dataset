import os
import glob
import json
import sys
import time
import uuid
import multiprocessing as mp
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

# --- Path setup ---
sys.path.append("/home/djy/feng/sam2")
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

WILDTRACK_ROOT = "/mnt/datasets/djy/WildTrack"
IMAGE_ROOT = os.path.join(WILDTRACK_ROOT, "Image_subsets")
ANNO_ROOT = os.path.join(WILDTRACK_ROOT, "annotations_positions")

# --- Helper functions ---

def check_geometry(bbox, img_w, img_h, min_area=500, edge_margin=5):
    x1, y1, x2, y2 = map(int, bbox)
    if (x2 - x1) * (y2 - y1) < min_area:
        return False
    if x1 < edge_margin or y1 < edge_margin or x2 > img_w - edge_margin or y2 > img_h - edge_margin:
        return False
    return True


def compute_iou(mask, bbox):
    h, w = mask.shape
    x1, y1, x2, y2 = map(int, bbox)
    bbox_mask = np.zeros((h, w), dtype=bool)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    bbox_mask[y1:y2, x1:x2] = True
    intersection = np.logical_and(mask, bbox_mask).sum()
    union = np.logical_or(mask, bbox_mask).sum()
    if union == 0:
        return 0.0
    return intersection / union


def apply_non_overlapping_constraints(pred_masks):
    batch_size = pred_masks.size(0)
    if batch_size == 1:
        return pred_masks
    max_obj_inds = torch.argmax(pred_masks, dim=0, keepdim=True)
    batch_obj_inds = torch.arange(batch_size, device=pred_masks.device)[:, None, None, None]
    keep = max_obj_inds == batch_obj_inds
    pred_masks = torch.where(keep, pred_masks, torch.clamp(pred_masks, max=-10.0))
    return pred_masks


_MODEL_CACHE = {}


def init_models(gpu_id):
    if gpu_id in _MODEL_CACHE:
        return _MODEL_CACHE[gpu_id]

    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    device_type = "cuda" if torch.cuda.is_available() else "cpu"

    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    feature_model = AutoModel.from_pretrained("facebook/dinov2-small").to(device)
    feature_model.eval()

    checkpoint = "/home/djy/feng/sam2/checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint))

    _MODEL_CACHE[gpu_id] = {
        "device": device,
        "device_type": device_type,
        "processor": processor,
        "feature_model": feature_model,
        "predictor": predictor,
    }
    return _MODEL_CACHE[gpu_id]


def extract_features(image_list, processor, feature_model, device):
    if not image_list:
        return None
    inputs = processor(images=image_list, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = feature_model(**inputs)
    return outputs.last_hidden_state[:, 0, :].cpu()


def furthest_point_sampling(embeddings, k=4):
    num_samples = embeddings.shape[0]
    if num_samples <= k:
        return list(range(num_samples))
    selected_indices = [0]
    distances = torch.norm(embeddings - embeddings[0], dim=1)
    for _ in range(1, k):
        farthest_idx = torch.argmax(distances).item()
        selected_indices.append(farthest_idx)
        new_distances = torch.norm(embeddings - embeddings[farthest_idx], dim=1)
        distances = torch.min(distances, new_distances)
    return selected_indices


def get_all_frame_files():
    return sorted(glob.glob(os.path.join(ANNO_ROOT, "*.json")))


def iter_frame_files(frame_files):
    for json_path in frame_files:
        frame_id = os.path.splitext(os.path.basename(json_path))[0]
        yield frame_id, json_path


def load_frame_annotations(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def process_frame_file(frame_id, json_path, predictor, device_type, temp_dir, out_jsonl):
    try:
        data = load_frame_annotations(json_path)
    except Exception as e:
        print(f"Failed to read {json_path}: {e}")
        return

    view_entries = {i: [] for i in range(7)}
    for person in data:
        person_id = person.get("personID")
        views = person.get("views", [])
        for view in views:
            view_num = view.get("viewNum")
            xmin, ymin = view.get("xmin", -1), view.get("ymin", -1)
            xmax, ymax = view.get("xmax", -1), view.get("ymax", -1)
            if xmin < 0 or ymin < 0 or xmax < 0 or ymax < 0:
                continue
            if view_num is None or view_num not in view_entries:
                continue
            view_entries[view_num].append((person_id, [xmin, ymin, xmax, ymax]))

    for view_num, entries in view_entries.items():
        if not entries:
            continue
        img_path = os.path.join(IMAGE_ROOT, f"C{view_num + 1}", f"{frame_id}.png")
        if not os.path.exists(img_path):
            continue

        img = Image.open(img_path).convert("RGB")
        img_array = np.array(img)
        h, w = img_array.shape[:2]

        valid_person_ids = []
        valid_boxes_input = []
        for person_id, bbox in entries:
            if check_geometry(bbox, w, h, min_area=500, edge_margin=5):
                valid_person_ids.append(person_id)
                valid_boxes_input.append(bbox)

        if not valid_boxes_input:
            continue

        with torch.inference_mode(), torch.autocast(device_type, dtype=torch.bfloat16):
            predictor.set_image(img_array)
            _, _, low_res_logits = predictor.predict(
                point_coords=None,
                point_labels=None,
                box=np.array(valid_boxes_input),
                multimask_output=False,
                return_logits=True,
            )

            logits_tensor = torch.from_numpy(low_res_logits).to(predictor.model.device)
            if logits_tensor.dim() == 3:
                logits_tensor = logits_tensor.unsqueeze(1)

            high_res_logits = torch.nn.functional.interpolate(
                logits_tensor,
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            non_overlap_logits = apply_non_overlapping_constraints(high_res_logits)
            mask_out = (non_overlap_logits > 0.0).cpu().numpy()

        for idx, person_id in enumerate(valid_person_ids):
            obj_mask = mask_out[idx].squeeze() > 0
            bbox = valid_boxes_input[idx]
            iou_score = compute_iou(obj_mask, bbox)
            if iou_score < 0.1:
                continue

            masked_img = img_array.copy()
            masked_img[~obj_mask] = 0
            x1, y1, x2, y2 = map(int, bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            crop_arr = masked_img[y1:y2, x1:x2]
            gray = cv2.cvtColor(crop_arr, cv2.COLOR_RGB2GRAY)
            blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

            if blur_score > 30.0:
                person_dir = os.path.join(temp_dir, str(person_id))
                os.makedirs(person_dir, exist_ok=True)
                filename = f"frame_{int(frame_id):08d}_cam{view_num + 1}_{uuid.uuid4().hex}.jpg"
                crop_path = os.path.join(person_dir, filename)
                Image.fromarray(crop_arr).save(crop_path, quality=95)

                record = {
                    "person_id": int(person_id),
                    "frame": int(frame_id),
                    "view": int(view_num),
                    "crop_path": crop_path,
                    "blur_score": float(blur_score),
                    "iou": float(iou_score),
                }
                out_jsonl.write(json.dumps(record, ensure_ascii=True) + "\n")


def worker_process(worker_id, gpu_id, frame_files, temp_root, counter):
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
    models = init_models(gpu_id)
    predictor = models["predictor"]
    device_type = models["device_type"]

    temp_dir = os.path.join(temp_root, f"worker_{worker_id}")
    os.makedirs(temp_dir, exist_ok=True)
    jsonl_path = os.path.join(temp_root, f"worker_{worker_id}.jsonl")

    with open(jsonl_path, "w", encoding="utf-8") as out_jsonl:
        for frame_id, json_path in iter_frame_files(frame_files):
            process_frame_file(frame_id, json_path, predictor, device_type, temp_dir, out_jsonl)
            with counter.get_lock():
                counter.value += 1


def load_candidates_from_jsonl(jsonl_paths):
    candidates = defaultdict(list)
    for jsonl_path in jsonl_paths:
        if not os.path.exists(jsonl_path):
            continue
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                candidates[record["person_id"]].append(record)
    return candidates


def process_sequence(seq):
    num_gpus = int(os.getenv("WILDTRACK_NUM_GPUS", "1"))
    num_gpus = max(1, num_gpus)
    num_workers = int(os.getenv("WILDTRACK_NUM_WORKERS", str(num_gpus)))
    num_workers = max(1, num_workers)

    frame_files = get_all_frame_files()
    if not frame_files:
        print("No frame annotations found.")
        return

    temp_root = os.path.abspath(f"./selected_masked_frames/tmp_{int(time.time())}")
    os.makedirs(temp_root, exist_ok=True)

    if num_workers > 1:
        print(f"Processing frames in parallel with {num_workers} workers...")
        chunks = [[] for _ in range(num_workers)]
        for idx, frame_path in enumerate(frame_files):
            chunks[idx % num_workers].append(frame_path)

        ctx = mp.get_context("spawn")
        counter = ctx.Value("i", 0)
        processes = []
        for worker_id, chunk in enumerate(chunks):
            gpu_id = worker_id % num_gpus
            p = ctx.Process(target=worker_process, args=(worker_id, gpu_id, chunk, temp_root, counter))
            p.start()
            processes.append(p)

        total_frames = len(frame_files)
        with tqdm(total=total_frames, desc="Frames", unit="frame") as pbar:
            last_done = 0
            while True:
                alive = any(p.is_alive() for p in processes)
                with counter.get_lock():
                    done = counter.value
                if done > last_done:
                    pbar.update(done - last_done)
                    last_done = done
                if not alive:
                    break
                time.sleep(0.5)

        for p in processes:
            p.join()
    else:
        print("Processing frames in single process...")
        ctx = mp.get_context("spawn")
        counter = ctx.Value("i", 0)
        worker_process(0, 0, frame_files, temp_root, counter)

    jsonl_paths = sorted(glob.glob(os.path.join(temp_root, "worker_*.jsonl")))
    candidates = load_candidates_from_jsonl(jsonl_paths)

    print("Selecting best frames...")
    output_dir = f"./selected_masked_frames/images/{seq:04d}"
    os.makedirs(output_dir, exist_ok=True)

    txt_output_path = f"./selected_masked_frames/records/record_{seq:04d}.txt"
    os.makedirs(os.path.dirname(txt_output_path), exist_ok=True)
    with open(txt_output_path, "w", encoding="utf-8") as f:
        pass

    ASPECT_RATIO_THRES = 1.2
    TARGET_K = 4
    IOU_THRESHOLD = 0.5

    models = init_models(0)
    processor = models["processor"]
    feature_model = models["feature_model"]
    device = models["device"]

    for person_id, items in tqdm(candidates.items(), desc="Selecting"):
        if len(items) == 0:
            continue

        # Add 'area' to items
        for x in items:
            with Image.open(x["crop_path"]) as img:
                x["area"] = img.width * img.height
                x["w"] = img.width
                x["h"] = img.height

        # Sort by area (descending) as primary key, then IoU, then blur_score
        # Filtering logic:
        # 1. Keep only items with IoU > IOU_THRESHOLD (if any exist)
        # 2. Sort remaining by Area (highest priority)
        # 3. Take top candidates

        # Relaxed filtering: if no good IoU, keep all.
        high_quality_items = [x for x in items if x["iou"] > IOU_THRESHOLD]
        if not high_quality_items:
            high_quality_items = items

        # Primary Sort: Area -> IoU -> Blur
        high_quality_items.sort(key=lambda x: (x["area"], x["iou"], x["blur_score"]), reverse=True)
        
        # Take a pool of top candidates based on Area
        active_items = high_quality_items[:20]

        side_views = []
        front_rear_views = []
        for item in active_items:
            ratio = item["w"] / item["h"]
            if ratio > ASPECT_RATIO_THRES:
                side_views.append(item)
            else:
                front_rear_views.append(item)

        final_selection = []

        def sample_from_group(group_items, k_needed):
            if not group_items:
                return []
            if len(group_items) <= k_needed:
                return group_items
            
            # Use 'area' and 'blur_score' to prioritize (mainly area)
            group_items.sort(key=lambda x: (x["area"], x["blur_score"]), reverse=True)
            
            # Simple top-k selection by Area
            best_items = group_items[:k_needed]
            
            # Optional: if you really want diversity without DINO, you can filter by view here
            # but usually top-k by Area already spans good views if views are balanced.
            # If multi-view is critical, ensure 'best_items' come from different views if possible?
            # For now, stick to Area/IoU strictly.
            return best_items

        if side_views and front_rear_views:
            final_selection.extend(sample_from_group(side_views, 2))
            final_selection.extend(sample_from_group(front_rear_views, 2))
        elif side_views:
            final_selection.extend(sample_from_group(side_views, TARGET_K))
        else:
            final_selection.extend(sample_from_group(front_rear_views, TARGET_K))

        if final_selection:
            with open(txt_output_path, "a", encoding="utf-8") as f:
                frame_keys = [f"{x['frame']:08d}:C{x['view'] + 1}" for x in final_selection]
                f.write(f"{person_id} person {' '.join(frame_keys)}\n")

        obj_dir = os.path.join(output_dir, str(person_id))
        os.makedirs(obj_dir, exist_ok=True)

        for item in final_selection:
            frame_idx = item["frame"]
            view_num = item["view"]
            filename = f"frame_{frame_idx:08d}_cam{view_num + 1}.jpg"
            save_path = os.path.join(obj_dir, filename)
            with Image.open(item["crop_path"]) as img:
                img.save(save_path, quality=95)

    print("Done. Check", output_dir)
