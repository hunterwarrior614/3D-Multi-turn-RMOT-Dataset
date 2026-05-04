## 视频序列划分
将每个视频序列用重叠滑动窗口法，按固定步长（如24帧）对视频序列划分为若干长度固定（如32帧）的小片段，不满长度要求的片段舍弃。
## 数据准备
对于划分后的每一个视频片段，将对应帧的所有坐标（/mnt/datasets/djy/KITTI/label_world_camera0_frame 提供）、出现的所有物体的文本描述（/mnt/datasets/djy/KITTI/instance_text_description 提供）和相机坐标与位姿，整理为JSON格式（格式见 prompt.md 中的 few-shot example 的 input）
同时提取出视频片段的关键帧
## 用 Qwen3-VL 生成多轮对话
将 prompt.md 作为提示词，整理好的 JSON 数据和关键帧作为输入，用 Qwen3-VL-8B-Instruct（在/mnt/datasets/djy/Qwen/Qwen3-VL-8B-Instruct）生成多轮对话
## 保存
每针对一个视频片段生成完多轮对话，就将对话内容保存到文本文件中。
保存到 /home/djy/feng/generate_conversations/output_conversations 的对应视频序列的文件夹下，命名方式用片段对应的帧范围，例如 000000-000031.txt
