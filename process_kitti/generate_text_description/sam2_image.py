import os
import numpy as np
import torch
from PIL import Image
import sys
from tqdm import tqdm
import cv2
from transformers import AutoImageProcessor, AutoModel
from collections import Counter

# --- 路径设置 ---
sys.path.append('/home/djy/feng/sam2')
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'  # Moved to pipeline control

# --- 辅助函数定义 ---

def check_geometry(bbox, img_w, img_h, min_area=1000, edge_margin=5):
    """ Level 1: 极速几何筛选 """
    x1, y1, x2, y2 = map(int, bbox)
    if (x2 - x1) * (y2 - y1) < min_area: return False
    if x1 < edge_margin or y1 < edge_margin or x2 > img_w - edge_margin or y2 > img_h - edge_margin: return False
    return True

def compute_iou(mask, bbox):
    """ 计算二进制 Mask 和 BBox 的 IoU """
    # Mask 是全图大小的 bool 矩阵
    h, w = mask.shape
    x1, y1, x2, y2 = map(int, bbox)
    
    # 创建 BBox 的 Mask
    bbox_mask = np.zeros((h, w), dtype=bool)
    # 确保坐标在图像范围内
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    bbox_mask[y1:y2, x1:x2] = True
    
    # 计算交并比
    intersection = np.logical_and(mask, bbox_mask).sum()
    union = np.logical_or(mask, bbox_mask).sum()
    
    if union == 0: return 0.0
    return intersection / union

def apply_non_overlapping_constraints(pred_masks):
    """
    对预测的 masks 应用非重叠约束。
    原理：在每个像素位置，只保留分数(logits)最高的对象，抑制其他对象。
    """
    batch_size = pred_masks.size(0)
    if batch_size == 1:
        return pred_masks

    # max_obj_inds: 在 dim=0 (对象维度) 上找到分值最大的索引
    max_obj_inds = torch.argmax(pred_masks, dim=0, keepdim=True)
    
    # batch_obj_inds: 生成对应的对象索引 [0, 1, 2, ...]
    batch_obj_inds = torch.arange(batch_size, device=pred_masks.device)[:, None, None, None]
    
    # 只有当该对象的分数是所有对象中最大的时候才保留
    keep = max_obj_inds == batch_obj_inds
    
    # 对重叠区域（非最大值）进行抑制，将其设为非常小的负数 (-10.0)
    pred_masks = torch.where(keep, pred_masks, torch.clamp(pred_masks, max=-10.0))
    return pred_masks

# --- 模型加载 ---

print("Loading Feature Extractor (DINOv2)...")
processor = AutoImageProcessor.from_pretrained('facebook/dinov2-small')
feature_model = AutoModel.from_pretrained('facebook/dinov2-small').to('cuda')
feature_model.eval()

def extract_features(image_list):
    if not image_list: return None
    inputs = processor(images=image_list, return_tensors="pt").to('cuda')
    with torch.no_grad():
        outputs = feature_model(**inputs)
    return outputs.last_hidden_state[:, 0, :].cpu()

def furthest_point_sampling(embeddings, k=4):
    num_samples = embeddings.shape[0]
    if num_samples <= k: return list(range(num_samples))
    selected_indices = [0]
    distances = torch.norm(embeddings - embeddings[0], dim=1)
    for _ in range(1, k):
        farthest_idx = torch.argmax(distances).item()
        selected_indices.append(farthest_idx)
        new_distances = torch.norm(embeddings - embeddings[farthest_idx], dim=1)
        distances = torch.min(distances, new_distances)
    return selected_indices

print("Loading SAM2 model...")
checkpoint = "/home/djy/feng/sam2/checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint))
print("SAM2 model loaded.")

# --- 数据加载 ---
def process_sequence(seq):
    image_folder_path = f"/mnt/datasets/djy/KITTI/data_tracking_image_2/training/image_02/{seq:04d}"
    images = []
    # 预加载所有图片到内存（如果内存不够，可以在循环里读）
    for image_name in sorted(os.listdir(image_folder_path)):
        image_path = os.path.join(image_folder_path, image_name)
        image = Image.open(image_path)
        images.append(np.array(image.convert("RGB")))

    txt_path = f"/mnt/datasets/djy/KITTI/data_tracking_label_2/training/label_02/{seq:04d}.txt"
    boxes_frame = {}
    obj_type_history = {}
    with open(txt_path, 'r') as f:
        for line in f:
            columns = line.strip().split()
            frame_idx = int(columns[0])
            obj_id = int(columns[1])
            if obj_id == -1: continue
            obj_type = columns[2]
            x1, y1, x2, y2 = float(columns[6]), float(columns[7]), float(columns[8]), float(columns[9])
            boxes_frame.setdefault(frame_idx, {})[obj_id] = [x1, y1, x2, y2]
            obj_type_history.setdefault(obj_id, []).append(obj_type)

    obj_type_map = {}
    for obj_id, types in obj_type_history.items():
        if types:
            obj_type_map[obj_id] = Counter(types).most_common(1)[0][0]
        else:
            obj_type_map[obj_id] = "unknown"

    # 存储候选帧结构： candidates[obj_id] =List of dicts
    candidates = {}

    print("Processing frames...")
    for frame_idx, boxes in tqdm(boxes_frame.items(), desc="Processing Frames"):
        if frame_idx >= len(images): break
        img_array = images[frame_idx]
        h, w = img_array.shape[:2]
        
        valid_obj_ids = []
        valid_boxes_input = []
        
        # --- Level 1: 几何预筛 ---
        for obj_id, bbox in boxes.items():
            if check_geometry(bbox, w, h, min_area=1000, edge_margin=5):
                valid_obj_ids.append(obj_id)
                valid_boxes_input.append(bbox)
                
        if not valid_boxes_input: continue

        # --- SAM2 推理 ---
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            predictor.set_image(img_array)
            # 获取未阈值化的 logits
            _, _, low_res_logits = predictor.predict(
                point_coords=None, point_labels=None,
                box=np.array(valid_boxes_input), multimask_output=False,
                return_logits=True
            )
            
            # 将 logits 转为 Tensor
            logits_tensor = torch.from_numpy(low_res_logits).to(predictor.model.device)
            
            # 此时 logits_tensor 形状可能为 (N, 256, 256)，interpolate 需要 (N, C, H, W)
            if logits_tensor.dim() == 3:
                logits_tensor = logits_tensor.unsqueeze(1)
                
            # 插值到原图大小
            high_res_logits = torch.nn.functional.interpolate(
                logits_tensor,
                size=(h, w),
                mode="bilinear",
                align_corners=False
            )
            
            # 应用非重叠约束
            non_overlap_logits = apply_non_overlapping_constraints(high_res_logits)
            
            # 转换为最终掩码 (N, 1, H, W)
            mask_out = (non_overlap_logits > 0.0).cpu().numpy()

        # --- 后处理 (IoU + 抠图 + 清晰度) ---
        for idx, obj_id in enumerate(valid_obj_ids):
            obj_mask = mask_out[idx].squeeze() > 0
            bbox = valid_boxes_input[idx]
            
            # --- 新增: IoU 筛选逻辑 ---
            # 计算 Mask 和 BBox 的吻合度
            iou_score = compute_iou(obj_mask, bbox)
            
            # 如果 IoU 极低 (例如 < 0.1)，说明 SAM2 几乎没分割出东西，或者分割偏离严重
            # 这种垃圾数据直接丢弃，不存入 candidates
            if iou_score < 0.1: 
                continue

            # 抠图
            masked_img = img_array.copy()
            masked_img[~obj_mask] = 0 
            x1, y1, x2, y2 = map(int, bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1: continue
                
            crop_arr = masked_img[y1:y2, x1:x2]
            
            # Level 2: 清晰度计算
            gray = cv2.cvtColor(crop_arr, cv2.COLOR_RGB2GRAY)
            blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # 存入候选列表 (同时存入 IoU)
            if blur_score > 40.0: # 稍微放宽一点，后面再筛
                candidates.setdefault(obj_id, []).append({
                    'frame': frame_idx,
                    'crop': Image.fromarray(crop_arr), 
                    'blur_score': blur_score,
                    'iou': iou_score  # <--- 保存 IoU
                })

    # --- Step 2: 智能采样 (Geometry + IoU Aware) ---
    print("Selecting best frames...")
    output_dir = f"./selected_masked_frames/images/{seq:04d}"  # 根目录
    os.makedirs(output_dir, exist_ok=True)

    # 初始化记录文件
    txt_output_path = f"./selected_masked_frames/records/record_{seq:04d}.txt"
    os.makedirs(os.path.dirname(txt_output_path), exist_ok=True)
    with open(txt_output_path, "w") as f:
        pass

    ASPECT_RATIO_THRES = 1.2 
    TARGET_K = 4 
    IOU_THRESHOLD = 0.5

    for obj_id, items in tqdm(candidates.items(), desc="Generating Grids"):
        if len(items) == 0: continue

        # --- 软性 IoU 过滤 ---
        high_quality_items = [x for x in items if x['iou'] > IOU_THRESHOLD]
        if len(high_quality_items) < 1:
            items.sort(key=lambda x: x['iou'], reverse=True)
            active_items = items[:TARGET_K]
        else:
            active_items = high_quality_items

        # --- 视角分组逻辑 ---
        side_views = []
        front_rear_views = []
        for item in active_items:
            w, h = item['crop'].size
            ratio = w / h
            if ratio > ASPECT_RATIO_THRES:
                side_views.append(item)
            else:
                front_rear_views.append(item)
                
        # --- 分组采样 ---
        final_selection = []
        
        def sample_from_group(group_items, k_needed):
            if not group_items: return []
            if len(group_items) <= k_needed: return group_items
            group_items.sort(key=lambda x: x['blur_score'], reverse=True)
            high_quality_subset = group_items[:20] 
            subset_crops = [x['crop'] for x in high_quality_subset]
            embeddings = extract_features(subset_crops)
            indices = furthest_point_sampling(embeddings, k=k_needed)
            return [high_quality_subset[i] for i in indices]

        if side_views and front_rear_views:
            final_selection.extend(sample_from_group(side_views, 2))
            final_selection.extend(sample_from_group(front_rear_views, 2))
        elif side_views:
            final_selection.extend(sample_from_group(side_views, TARGET_K))
        else:
            final_selection.extend(sample_from_group(front_rear_views, TARGET_K))
            
        # 记录选取的帧到文本文件（可选）
        if final_selection:
            with open(txt_output_path, "a") as f:
                frame_indices = [str(x['frame']) for x in final_selection]
                obj_type = obj_type_map.get(obj_id, "unknown")
                f.write(f"{obj_id} {obj_type} {' '.join(frame_indices)}\n")

        # --- 修改点：为每个物体创建子文件夹，保存每帧裁剪图 ---
        obj_dir = os.path.join(output_dir, str(obj_id))
        os.makedirs(obj_dir, exist_ok=True)

        for idx, item in enumerate(final_selection):
            crop_img = item['crop']  # PIL Image object
            frame_idx = item['frame']
            # 生成文件名，例如 "frame_000012.jpg" 或使用序号
            # 这里使用帧号，并填充到6位以便排序
            filename = f"frame_{frame_idx:06d}.jpg"
            save_path = os.path.join(obj_dir, filename)
            crop_img.save(save_path, quality=95)
            # 如果你希望同时保存原始帧号，也可以再保存一个包含帧号信息的txt，但文本文件已经记录了

    print("Done. Check", output_dir)