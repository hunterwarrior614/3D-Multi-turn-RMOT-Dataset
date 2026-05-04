import os
import glob
import json
import sys
import time
import multiprocessing as mp
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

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

def init_models(gpu_id):
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    checkpoint = "/home/djy/feng/sam2/checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    
    # Build predictor
    predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint, device=device))
    return predictor

def load_frame_annotations(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)

# --- Workers ---

def scan_worker(file_indices, all_files, return_dict, worker_id):
    local_candidates = defaultdict(list)
    for idx in file_indices:
        json_path = all_files[idx]
        frame_id = os.path.splitext(os.path.basename(json_path))[0]
        try:
            data = load_frame_annotations(json_path)
            for person in data:
                person_id = person.get("personID")
                views = person.get("views", [])
                for view in views:
                    view_num = view.get("viewNum")
                    xmin = view.get("xmin", -1)
                    ymin = view.get("ymin", -1)
                    xmax = view.get("xmax", -1)
                    ymax = view.get("ymax", -1)
                    
                    if xmin < 0 or ymin < 0 or xmax < 0 or ymax < 0:
                        continue
                    
                    bbox_w = xmax - xmin
                    bbox_h = ymax - ymin
                    area = bbox_w * bbox_h
                    
                    # Filter: Minimum Size Requirements
                    if area < 500 or bbox_w < 15 or bbox_h < 30: 
                        continue
                        
                    local_candidates[person_id].append({
                        "person_id": person_id,
                        "frame_id": frame_id,
                        "view_num": view_num,
                        "bbox": [xmin, ymin, xmax, ymax],
                        "area": area
                    })
        except Exception:
            continue
    return_dict[worker_id] = local_candidates

def process_worker(gpu_id, tasks, output_dir):
    try:
        if torch.cuda.is_available():
            torch.cuda.set_device(gpu_id)
        predictor = init_models(gpu_id)
    except Exception as e:
        print(f"Error initializing model on GPU {gpu_id}: {e}")
        return

    # Sort tasks by image to batch process
    tasks_by_image = defaultdict(list)
    for t in tasks:
        key = (t["frame_id"], t["view_num"])
        tasks_by_image[key].append(t)
        
    for (frame_id, view_num), image_tasks in tqdm(tasks_by_image.items(), position=gpu_id, desc=f"GPU {gpu_id}"):
        img_path = os.path.join(IMAGE_ROOT, f"C{view_num + 1}", f"{frame_id}.png")
        if not os.path.exists(img_path):
            continue
            
        try:
            pil_img = Image.open(img_path).convert("RGB")
            img_array = np.array(pil_img)
            h, w = img_array.shape[:2]

            valid_boxes = [t["bbox"] for t in image_tasks]
            
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                predictor.set_image(img_array)
                masks, _, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=np.array(valid_boxes),
                    multimask_output=False
                )
                
            # Process outputs
            if isinstance(masks, torch.Tensor):
                masks = masks.cpu().numpy()
                
            for idx, mask in enumerate(masks):
                # masks shape typically (B, 1, H, W) or (1, H, W) depending on version
                # If multimask_output=False, we get (1, H, W) usually.
                # If batch predict, it returns (B, 1, H, W).
                
                obj_mask = mask.squeeze() > 0

                task = image_tasks[idx]
                bbox = task["bbox"]
                
                # Filter 1: IoU
                if compute_iou(obj_mask, bbox) < 0.1:
                    continue
                
                x1, y1, x2, y2 = map(int, bbox)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                if x2 <= x1 or y2 <= y1:
                    continue

                # Filter 2: Mask Occupancy inside BBox
                # Check if mask is mostly empty relative to the bounding box
                bbox_area = (x2 - x1) * (y2 - y1)
                mask_inside_bbox = obj_mask[y1:y2, x1:x2]
                mask_area = np.sum(mask_inside_bbox)
                
                # If mask covers less than 20% of the bbox, it's likely a bad segmentation or mostly black image
                if mask_area / (bbox_area + 1e-6) < 0.2:
                    continue

                masked_img = img_array.copy()
                masked_img[~obj_mask] = 0
                
                crop = masked_img[y1:y2, x1:x2]
                
                # Filter 3: Final Crop Size (Qwen Requirements)
                crop_h, crop_w = crop.shape[:2]
                if crop_w < 20 or crop_h < 20: 
                    continue

                person_dir = os.path.join(output_dir, str(task["person_id"]))
                os.makedirs(person_dir, exist_ok=True)
                
                filename = f"frame_{frame_id}_cam{view_num + 1}.jpg"
                Image.fromarray(crop).save(os.path.join(person_dir, filename))
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

def process_sequence(seq):
    print(f"=== Optimized SAM2 Pipeline for sequence {seq} ===")
    files = sorted(glob.glob(os.path.join(ANNO_ROOT, "*.json")))
    if not files:
        print("No annotations found")
        return

    # 1. Scan
    print("Scanning annotations...")
    num_scan_workers = 8
    manager = mp.Manager()
    return_dict = manager.dict()
    file_indices = list(range(len(files)))
    chunks = np.array_split(file_indices, num_scan_workers)
    
    procs = []
    for i in range(num_scan_workers):
        p = mp.Process(target=scan_worker, args=(chunks[i], files, return_dict, i))
        procs.append(p)
        p.start()
    for p in procs: p.join()
    
    candidates = defaultdict(list)
    for d in return_dict.values():
        for pid, items in d.items():
            candidates[pid].extend(items)
            
    # 2. Select: Prioritize Multi-View Coverage, then Area
    print("Selecting best frames (Multiview + Area)...")
    selected_tasks = []
    
    # Target K=6 slightly more than 4 to allow multi-view coverage
    TARGET_K = 6 
    
    for pid, items in candidates.items():
        if not items:
            continue
            
        # Sort all by area descending first
        items.sort(key=lambda x: x["area"], reverse=True)
        max_area = items[0]["area"]
        
        # Filter out very small items relative to the best view (e.g. < 10% of max area)
        # This prevents picking a tiny blob just because it's a different view
        valid_items = [x for x in items if x["area"] >= 0.1 * max_area]
        
        # Strategy: Pick best frame for EACH available view first
        view_best = {}
        processed_indices = set()
        
        for idx, item in enumerate(valid_items):
            v = item["view_num"]
            if v not in view_best:
                view_best[v] = item
                processed_indices.add(idx)
        
        # Collect these best-per-view items
        primary_selection = list(view_best.values())
        
        # If we have more than TARGET_K views, take the top K by area
        if len(primary_selection) > TARGET_K:
            primary_selection.sort(key=lambda x: x["area"], reverse=True)
            final_selection = primary_selection[:TARGET_K]
        else:
            final_selection = primary_selection
            
            # Fill up remaining slots with next best area frames (regardless of view)
            needed = TARGET_K - len(final_selection)
            if needed > 0:
                remaining_candidates = []
                for idx, item in enumerate(valid_items):
                    if idx not in processed_indices:
                        remaining_candidates.append(item)
                
                # These are already sorted by area because valid_items was sorted
                final_selection.extend(remaining_candidates[:needed])
        
        selected_tasks.extend(final_selection)
        
    print(f"Selected {len(selected_tasks)} tasks from {len(candidates)} people.")
    
    # 3. Process
    output_dir = f"./selected_masked_frames/images/{seq:04d}"
    os.makedirs(output_dir, exist_ok=True)
    
    num_gpus = int(os.getenv("WILDTRACK_NUM_GPUS", "1"))
    if torch.cuda.device_count() < num_gpus:
        num_gpus = max(1, torch.cuda.device_count())
    
    print(f"Processing on {num_gpus} GPUs...")
    
    sub_tasks = [[] for _ in range(num_gpus)]
    for i, t in enumerate(selected_tasks):
        sub_tasks[i % num_gpus].append(t)
        
    gpu_procs = []
    for i in range(num_gpus):
        p = mp.Process(target=process_worker, args=(i, sub_tasks[i], output_dir))
        gpu_procs.append(p)
        p.start()
    for p in gpu_procs: p.join()

    print(f"Done. Check {output_dir}")
