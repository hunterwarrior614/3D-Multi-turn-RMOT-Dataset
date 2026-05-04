import cv2
import numpy as np
import os
import glob
import shutil
import argparse
import sys

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, desc=None):
        return iterable


def calculate_optical_flow_score(prev_gray, curr_gray):
    """
    计算两帧之间的稠密光流平均幅值。
    返回值越高表示运动越剧烈。
    """
    if prev_gray.shape != curr_gray.shape:
        curr_gray = cv2.resize(curr_gray, (prev_gray.shape[1], prev_gray.shape[0]))

    # 使用 Farneback 光流算法
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    # 计算光流矢量的幅值和角度
    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    # 返回平均幅值作为运动评分
    return np.mean(magnitude)


def calculate_orb_similarity(prev_gray, curr_gray, orb):
    """
    计算基于 ORB 特征匹配的相似度。
    返回值为 (0, 1) 之间的分数，越高表示越相似。
    """
    if prev_gray.shape != curr_gray.shape:
        curr_gray = cv2.resize(curr_gray, (prev_gray.shape[1], prev_gray.shape[0]))

    # 检测关键点和计算描述符
    kp1, des1 = orb.detectAndCompute(prev_gray, None)
    kp2, des2 = orb.detectAndCompute(curr_gray, None)

    # 如果无法提取特征，认为完全不同（或者完全相同，取决于具体情况，这里假设不同更安全）
    if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
        return 0.0

    # 使用汉明距离进行暴力匹配
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)

    # 简单的相似度度量：匹配点数 / 最大可能关键点数
    # 为了更鲁棒，可以只考虑距离较小的优秀匹配，但 crossCheck=True 已经过滤了一部分
    max_kp = max(len(kp1), len(kp2))
    if max_kp == 0:
        return 1.0

    return len(matches) / max_kp


def extract_keyframes(
    input_dir,
    output_dir,
    flow_weight=0.5,
    orb_weight=0.5,
    threshold=1.0,
    min_interval=5,
):
    """
    基于光流和ORB特征融合提取关键帧。

    Args:
        input_dir: 包含图像序列的文件夹路径。
        output_dir: 关键帧保存路径。
        flow_weight: 光流分数的权重。
        orb_weight: ORB差异分数的权重。
        threshold: 融合分数的阈值，超过此值则判定为关键帧。
        min_interval: 两个关键帧之间的最小帧间隔。
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 获取所有图片文件并按文件名排序
    # 假设文件名是数字或者可以排序的字符串
    extensions = ['*.png', '*.jpg', '*.jpeg']
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(input_dir, ext)))

    # 尝试按数字排序文件名
    try:
        image_files.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    except ValueError:
        image_files.sort()

    if not image_files:
        print(f"在 {input_dir} 中未找到图片。")
        return

    # 初始化 ORB 检测器
    orb = cv2.ORB_create(nfeatures=1000)

    # 第一帧总是关键帧
    prev_frame_path = image_files[0]
    prev_frame = cv2.imread(prev_frame_path)
    if prev_frame is None:
        print(f"无法读取第一帧: {prev_frame_path}")
        return
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    selected_frames = [prev_frame_path]
    shutil.copy(
        prev_frame_path, os.path.join(output_dir, os.path.basename(prev_frame_path))
    )

    print(f"帧 0 (Start): 关键帧")

    last_keyframe_idx = 0

    # 使用 tqdm 显示进度
    pbar = tqdm(range(1, len(image_files)), desc="Processing frames")
    for i in pbar:
        curr_frame_path = image_files[i]
        curr_frame = cv2.imread(curr_frame_path)
        if curr_frame is None:
            continue
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        # 强制最小间隔
        if i - last_keyframe_idx < min_interval:
            continue

        # 1. 计算光流分数 (Motion) -> 归一化处理往往较难，这里直接用原始幅值，一般在 0~5 之间
        raw_flow_score = calculate_optical_flow_score(prev_gray, curr_gray)
        # 简单的归一化: 假设平均移动超过 2 像素算很大，映射到 0~1
        # 调整：光流经常很小，0.5-2.0 之间
        # 放大一点供观察
        norm_flow_score = min(raw_flow_score / 2.0, 1.0)

        # 2. 计算 ORB 相似度 (Structure) -> 0~1，1表示完全相同
        orb_sim = calculate_orb_similarity(prev_gray, curr_gray, orb)
        # 转换为差异分数：1 - similarity，范围 0-1
        orb_diff_score = 1.0 - orb_sim

        # 3. 融合分数
        # Score = w1 * Flow_Motion + w2 * ORB_Change
        # 分数越高表示变化越大
        fusion_score = (flow_weight * norm_flow_score) + (orb_weight * orb_diff_score)

        is_keyframe = False

        # 注意: 这里的 threshold 需要根据实际数据调整
        # 光流归一化后大概 0.1~0.5，ORB差异大概 0.2~0.6 (假设有不少匹配)
        # 如果 fusion_score > threshold 则认为是关键帧
        if fusion_score > threshold:
            is_keyframe = True

        if is_keyframe:
            # print(f"Frame {i}: Keyframe (Score: {fusion_score:.2f} | Flow: {norm_flow_score:.2f}, ORB_Diff: {orb_diff_score:.2f})")
            shutil.copy(
                curr_frame_path,
                os.path.join(output_dir, os.path.basename(curr_frame_path)),
            )
            selected_frames.append(curr_frame_path)

            # 更新参考帧为当前关键帧
            prev_gray = curr_gray
            last_keyframe_idx = i

    print(
        f"提取完成。共提取 {len(selected_frames)}/{len(image_files)} 帧。保存至: {output_dir}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="使用光流和ORB特征提取视频序列关键帧。"
    )
    parser.add_argument(
        "--input", "-i", type=str, default="sample", help="输入图像序列文件夹路径"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="sample_keyframes",
        help="输出关键帧文件夹路径",
    )
    parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=0.85,
        help="判定为关键帧的融合分数阈值 (0-1)",
    )
    parser.add_argument(
        "--min_interval", "-m", type=int, default=5, help="关键帧最小间隔帧数"
    )

    args = parser.parse_args()

    print("正在初始化路径...")

    # 1. 保存原始输入
    raw_input = args.input
    raw_output = args.output

    # 2. 寻找输入路径
    # 候选路径列表
    candidates = [
        raw_input,
        os.path.join(os.getcwd(), raw_input),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), raw_input),
    ]

    final_input = None
    for cand in candidates:
        if os.path.exists(cand):
            final_input = os.path.abspath(cand)
            print(f"找到输入路径: {final_input}")
            break

    if final_input is None:
        print(f"错误: 无法找到输入路径 '{raw_input}'")
        # 打印尝试过的路径以便调试
        print("尝试过以下路径:")
        for c in candidates:
            print(f" - {c}")
        sys.exit(1)

    # 3. 确定输出路径
    # 如果是相对路径，优先放在输入路径同级
    if not os.path.isabs(raw_output):
        # 放在 input 的父目录下
        parent_dir = os.path.dirname(final_input)
        final_output = os.path.join(parent_dir, raw_output)
    else:
        final_output = raw_output

    print(f"输出路径: {final_output}")

    extract_keyframes(
        final_input,
        final_output,
        threshold=args.threshold,
        min_interval=args.min_interval,
    )
