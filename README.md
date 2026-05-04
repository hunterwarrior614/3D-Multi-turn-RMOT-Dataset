# 3D 目标跟踪多轮对话数据集生成工作流

## 1. 项目介绍

本项目是一个**以 3D 目标跟踪为核心**的多轮对话数据集生成流水线。项目将不同场景下复杂的长视频序列转化为结构化的、时空对齐的对话问答数据。这种设计有效降低了大型视觉语言模型（VLM）处理粗糙长视频流时的幻觉，能够通过高质量中间结构为模型提供几何精准与逻辑可溯源的事实依据。

本项目目前已支持并在以下三大不同数据集场景下跑通，分别是：

- **APIDIS (过程代码：`process_apidis`)**
  针对篮球比赛场景：侧重多视角同步的关键帧采样与事件驱动特征（如：传球、投篮等动作记录）。
- **KITTI (过程代码：`process_kitti`)**
  针对自动驾驶场景：侧重 3D 轨迹建模与自车姿态（ego_pose）的交互，在构建流程中引入了两阶段外观描述文本与 SAM2 蒙版。
- **WildTrack (过程代码：`process_wildtrack`)**
  针对多视角行人跟踪场景：侧重多摄像机环境下的同步遮挡处理与行人个体特征的提取。

### 核心工作流（Pipeline）总结

我们的核心处理范式分为以下五个阶段：
1. **提取跟踪信息的时空结构**：从源标注构建包含目标位置信息、类别、尺寸及帧时序变化的 3D 边界框/轨迹记录。
2. **生成对象级视觉证据**：通过引入 **SAM 2 (Segment Anything Model 2)** 处理原始追踪框，生成清晰且边界明确的对象掩码切片（Masked Crops），并过滤掉低清晰度或严重遮挡的废片。
3. **视觉到文本的语义转译**：基于切片图像调用本地前馈模型 **Qwen3-VL** ，从像素级证据中提取并生成包含服饰、性别、颜色等细节信息的结构化文本描述。
4. **视频分段与时空上下文拼接 (Sliding Window)**：使用滑动窗口机制切分长序列为定长片段（Clip_len）。对每个片段提取关键帧并将该片段内活跃的所有追踪目标轨迹、语言语义表征（ego pose / event_text 等）组合成高度结构化关联的 `JSON` 对象。
5. **对话生成与大语言推理**：最终使用设计好的 `prompt` + `few-shot` 提示词模板，将上述片段级 JSON 表征连同关键帧输送给大语言模型智能体（例如 **Qwen-Max**），令其输出严谨、高质量的 3D 跟踪及时空推理多轮对话数据。

---

## 2. 安装方法

### 2.1 依赖环境要求

- **操作系统**：Linux 推荐 (或借助 WSL 的 Windows 端)
- **Python**：≥ 3.10
- **PyTorch**：≥ 2.5.1（并确保与您安装的 CUDA Toolkit 版本相匹配，如 `CUDA 12.1`）

### 2.2 环境配置步骤

推荐使用 Conda 管理虚拟环境。

```bash
# 1. 创建并激活虚拟环境
conda create -n 3d_dialog python=3.10 -y
conda activate 3d_dialog

# 2. 安装 PyTorch (以 CUDA 12.1 为例，详情见 pytorch.org)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2.3 核心依赖库安装

本工作流需依赖基础图像处理库、大模型推理库以及 OpenAI 包来访问百炼 Qwen API：

```bash
pip install numpy pillow opencv-python tqdm
pip install transformers accelerate  # 用于 Qwen3-VL 本地推理
pip install openai                 # 用于 Qwen-Plus/Max API 对接
```

### 2.4 安装 SAM 2

工作流使用并集成了 SAM2，需要进入内置的 `sam2` 模块目录进行编译与安装：

```bash
cd sam2
# 赋予安装必须的编译权限并安装 (可带上 [notebooks] 额外调试组件)
pip install -e ".[notebooks]"

# 返回主目录
cd ..
```
*注：如果在安装 SAM2 的 CUDA 扩展时遇到环境报错，您可以跳过 CUDA 扩展构建：*
`SAM2_BUILD_CUDA=0 pip install -e ".[notebooks]"`

### 2.5 API Key 配置

为了令 `generate_conversations` 有权限调用云端的推理服务(如 Qwen-Max)，需要在环境中暴露相应的 API 密钥，或者您可以修改各子模块目录下调用 API 的 `API_KEY` 代码配置（主要见各个 `qwen-api.py` 或 `generate_XXX.py`）。

```bash
export DASHSCOPE_API_KEY="your-api-key-here"
```

---

## 3. 运行指南

每个包含数据流程的文件夹均是隔离开发的子系统模块。

如要处理对应的任务集，请直接进入对应的数据夹（如 `cd process_kitti`），按照工作范式先后顺序依次运行子文件夹中的提取脚本：

1. `generate_text_description/` 下运行掩模生成(SAM2)脚本和文本翻译模型脚本。
2. `generate_conversations/` 下执行切片滑动拼接，及与云端或本地大模型进行对话生成的终末脚本。

各 `process_XXX` 目录内含有针对它们当前场景定制的 prompt 模板文件 (如 `prompt-long.md` / `few-shot-short.json`)，可直接做业务调试使用。