---
comments: true
---

# PaddleOCR-VL-1.8 简介

PaddleOCR 3.8.0 默认使用 PaddleOCR-VL-1.8 解析文档。产线先由 PP-DocLayoutV4 检测版面区域并确定阅读顺序，再将裁剪后的区域交给 0.9B VLM 识别，最终生成 Markdown 或 JSON。识别模型沿用 PaddleOCR-VL-1.5 和 1.6 的网络结构，并使用更新后的权重。[Hugging Face 模型卡](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8)

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/paddleocr-vl-1.8_metrics.png" alt="PaddleOCR-VL-1.8 文档解析精度和吞吐量概览" width="800" loading="lazy" />
</div>

## 技术架构

### PP-DocLayoutV4

PP-DocLayoutV4 在一次前向计算中预测版面元素类别、四边形边界和阅读顺序。D²RO 分别建模相邻元素的接续关系与全局先后关系。形变分支估计页面旋转、剪切和透视参数，可在识别前对裁剪区域做几何矫正。

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/architecture.png" alt="PP-DocLayoutV4 版面分析与 0.9B VLM 识别流程" width="800" loading="lazy" />
</div>

### 识别数据

训练数据重点覆盖生僻字、少数民族文字、复杂表格和公式等长尾样本。候选区域经过与评测数据去重、按任务标注和纠错，再与定向合成样本一起用于全参数监督微调。开发集上的错误分析用于改进下一轮的数据挖掘和合成策略。

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/data_engine.png" alt="PaddleOCR-VL-1.8 的训练数据构建和迭代流程" width="800" loading="lazy" />
</div>

## 本地使用

PaddleOCR 3.8.0 的 Python 下限为 3.9，依赖 PaddleX 3.8.x。环境配置见[安装指南](../../installation.md)。

命令行解析单页图片或整份 PDF。

```bash
paddleocr doc_parser -i document.pdf --pipeline_version v1.8 --save_path output
```

Python API 可以对多页解析结果进一步处理，合并跨页表格、调整标题层级并衔接跨页段落。

```python
from paddleocr import PaddleOCRVL

pipeline = PaddleOCRVL(pipeline_version="v1.8")
pages = list(pipeline.predict("document.pdf"))
for page in pipeline.restructure_pages(pages):
    page.save_to_markdown(save_path="output")
```

- 设置 `use_layout_deform=True`（CLI 为 `--use_layout_deform True`）可开启版面形变矫正。
- 图表和印章默认保留为图片。可通过 `use_chart_recognition=True` 和 `use_seal_recognition=True` 启用识别。
- 对至少两页调用 `restructure_pages()` 时，同时开启跨页表格合并和标题层级重排即可运行多页后处理。首次使用时从 BOS 下载模型。离线 Python 环境可提前解压[后处理模型包](https://paddle-model-ecology.bj.bcebos.com/paddlex/PaddleX3.0/doc_postprocess/PaddleOCR-VL-1.8-doc-postprocess-models.tar.gz)，并将 `PADDLEX_DOC_POSTPROCESS_MODELS` 指向包含 `bundle.json` 的目录。
- 需要沿用旧版产线时，设置 `pipeline_version="v1.6"`。完整参数见 [PaddleOCR-VL 教程](../../pipeline_usage/PaddleOCR-VL.md)。

## 通过 vLLM 加速 VLM 推理

在装有 NVIDIA Container Toolkit 的 Linux x86-64 主机上，可以使用 3.8 的 vLLM 0.19.0 镜像启动识别服务。示例在同一主机上运行服务端和 PaddleOCR 客户端，默认使用 GPU 0。

### 通过 PaddleOCR 启动服务

```bash
docker run --rm --gpus 'device=0' --network host \
    ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddleocr-genai-vllm-server:paddleocr3.8-nvidia-gpu-vllm0.19.0 \
    paddleocr genai_server --model_name PaddleOCR-VL-1.8-0.9B \
        --backend vllm --host 127.0.0.1 --port 8118
```

### 直接通过 vLLM 启动服务

也可以在同一个 3.8 镜像里用 `vllm serve` 加载 BOS 模型包。

```bash
mkdir -p models
curl -fL https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PaddleOCR-VL-1.8_infer.tar \
    | tar -xf - -C models

docker run --rm --gpus 'device=0' --network host \
    --mount "type=bind,source=$PWD/models/PaddleOCR-VL-1.8_infer,target=/model,readonly" \
    ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddleocr-genai-vllm-server:paddleocr3.8-nvidia-gpu-vllm0.19.0 \
    vllm serve /model --served-model-name PaddleOCR-VL-1.8-0.9B \
        --trust-remote-code --max-num-batched-tokens 16384 \
        --no-enable-prefix-caching --mm-processor-cache-gb 0 \
        --host 127.0.0.1 --port 8118
```

### 用 PaddleOCR 调用服务

服务就绪后，从另一终端检查模型列表，再运行 PaddleOCR 产线。

```bash
curl -fsS http://127.0.0.1:8118/v1/models
paddleocr doc_parser -i document.pdf --pipeline_version v1.8 \
    --vl_rec_backend vllm-server --vl_rec_server_url http://127.0.0.1:8118/v1 \
    --save_path output
```

## 使用 Transformers 识别单个区域

使用 Python 3.11 或更高版本的独立环境。以下示例对裁剪图执行文字识别。表格、图表、公式、文字定位和印章等任务的提示词见 [Hugging Face 模型卡](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8)。

```bash
python -m pip install "transformers[torch,vision]==5.25.0"
curl -fL https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/paddle_general_ocr_001.png \
    -o test.png
```

默认从 Hugging Face 加载模型。访问受限时可以先通过 `hf auth login` 登录，或将 `PADDLEOCR_VL_MODEL` 指向上文解压的本地模型目录。

```python
import os

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

checkpoint = os.environ.get("PADDLEOCR_VL_MODEL", "PaddlePaddle/PaddleOCR-VL-1.8")
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
model = AutoModelForImageTextToText.from_pretrained(checkpoint, dtype=dtype).to(device).eval()
processor = AutoProcessor.from_pretrained(checkpoint)

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": Image.open("test.png").convert("RGB")},
        {"type": "text", "text": "OCR:"},
    ],
}]
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    processor_kwargs={
        "images_kwargs": {
            "size": {
                "shortest_edge": processor.image_processor.size["shortest_edge"],
                "longest_edge": 1280 * 28 * 28,
            }
        },
    },
).to(device)

with torch.inference_mode():
    # 模型配置默认关闭 KV cache，开启后输出不变，解码速度明显提升。
    output = model.generate(**inputs, max_new_tokens=512, use_cache=True)
tokens = output[0, inputs["input_ids"].shape[-1]:].tolist()
print(processor.decode(tokens, skip_special_tokens=True))
```

## 3.8 部署镜像

镜像仓库地址为 `ccr-2vdh3abv-pub.cnc.bj.baidubce.com`。按部署方式选择对应的 3.8 标签。

| 组件 | 镜像仓库 | 在线标签 | 离线标签 |
| --- | --- | --- | --- |
| 通用 NVIDIA 产线 | `paddlepaddle/paddleocr-vl` | `paddleocr3.8-nvidia-gpu` | `paddleocr3.8-nvidia-gpu-offline` |
| SM120 产线（计算能力 12.0） | `paddlepaddle/paddleocr-vl` | `paddleocr3.8-nvidia-gpu-sm120` | `paddleocr3.8-nvidia-gpu-sm120-offline` |
| 共享 vLLM 0.19.0 服务 | `paddlepaddle/paddleocr-genai-vllm-server` | `paddleocr3.8-nvidia-gpu-vllm0.19.0` | `paddleocr3.8-nvidia-gpu-vllm0.19.0-offline` |

通用 NVIDIA 和 SM120 产线共用同一套 VLM 镜像。在线部署从 BOS 下载模型。离线产线镜像内置 PP-DocLayoutV4 和多页后处理模型，离线 VLM 镜像内置识别模型。分别参见[通用 NVIDIA 教程](../../pipeline_usage/PaddleOCR-VL.md)和 [SM120 教程](../../pipeline_usage/PaddleOCR-VL-NVIDIA-Blackwell.md)。

使用 PaddleX CLI 独立部署 VLM 时，可拉取 `paddlepaddle/paddlex-genai-vllm-server:paddlex3.8-vllm0.19.0`。

## 高稳定性服务化部署（HPS）

VL-1.8 使用 `paddlex/hps:paddlex3.8-gpu` 或 `paddlex/hps:paddlex3.8-cpu`，搭配 [3.8 版 VL-1.8 HPS SDK](https://paddle-model-ecology.bj.bcebos.com/paddlex/PaddleX3.0/deploy/paddlex_hps/public/sdks/v3.8/paddlex_hps_PaddleOCR-VL-1.8_sdk.tar.gz) 和上表中的 vLLM 服务镜像。CPU 基础镜像让 Triton 在 CPU 上运行产线，VLM 服务仍需 NVIDIA GPU。

HPS 的 VL-1.8 Compose 配置启动两个 vLLM HTTP 前端。多页结果可以使用 `/restructure-pages`，也可以在 `/layout-parsing` 请求中开启 `restructurePages`。启用 `mergeTables` 和 `relevelTitles` 以使用多页后处理。启动、端口和请求示例见 [HPS 部署指南](https://github.com/PaddlePaddle/PaddleOCR/blob/{{PADDLEOCR_GITHUB_REF}}/deploy/paddleocr_vl_docker/hps/README.md)。

3.8 镜像的端到端验证覆盖 A100 上的 HPS CPU 和 GPU 配置，以及 32 GB V100 上的通用 NVIDIA 在线和离线部署。使用 HPS 时，请确认驱动同时兼容 Triton 产线和 vLLM 容器。

<a id="evaluation"></a>
## 评测结果

以下结果来自模型卡。页面级评测开启了版面形变矫正，各基准使用对应的评测协议。

### 文档解析

#### OmniDocBench v1.6

按官方 `v1.6_full` 端到端协议评测，综合得分为 **97.44**，阅读顺序编辑距离为 **0.1131**。相比 VL-1.6，表格 TEDS 提升 1.80，TEDS-S 提升 1.20。[OmniDocBench 榜单](https://opendatalab.com/omnidocbench)

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/omnidocbench_v1.6.png" alt="OmniDocBench v1.6 端到端评测对比" width="800" loading="lazy" />
</div>

#### Real5-OmniDocBench

在倾斜、弯曲、扫描、光照和屏幕拍摄五个子集上的平均分为 **94.67**。倾斜和弯曲子集分别比 VL-1.6 提升 2.12 和 2.10 分。评测包含 6,775 张真实场景图像。[Real5-OmniDocBench 数据集](https://huggingface.co/datasets/PaddlePaddle/Real5-OmniDocBench)

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/real5_omnidocbench.png" alt="Real5-OmniDocBench 五类现实场景得分" width="800" loading="lazy" />
</div>

#### Wild-OmniDocBench

在 1,350 张包含真实混合退化的图像上，综合得分为 **91.18**，表格 TEDS 为 92.08，阅读顺序编辑距离为 0.0635。该基准使用 OmniDocBench v1.5 的评测协议。

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/wild_omnidocbench.png" alt="Wild-OmniDocBench 综合得分和子指标" width="800" loading="lazy" />
</div>

#### MDPBench

在 17 种语言、2,810 张图像上，综合得分为 **91.02**，拉丁文字和非拉丁文字分别为 90.93 和 91.80。

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/mdpbench.png" alt="MDPBench 整体、拉丁文字及非拉丁文字评测结果" width="800" loading="lazy" />
</div>

#### CHAOS-Bench

在相同版面模型下，VL-1.8 的忠实转写准确率为 **31.41**，VL-1.6 为 10.73。该基准通过对论文页面植入细微字符改动，评估模型能否照录页面上的拼写。

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/chaos_bench.png" alt="CHAOS-Bench 忠实转写评测结果" width="800" loading="lazy" />
</div>

### 识别子能力

内部评测使用各版本的识别模型，独立测量其表格、古籍、生僻字、文本行和文本检测能力。生僻字的 `1 − CER` 从 VL-1.6 的 47.92% 提升至 **98.91%**。

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/inhouse_core.png" alt="表格、古籍、生僻字、文本行和文本检测内部评测" width="800" loading="lazy" />
</div>

CMLOCRBench 覆盖藏文、传统蒙古文、维吾尔语、哈萨克语、凉山规范彝文、朝鲜语、壮语和白语，共 2,088 页。图中以小数表示宏平均 `1 − CER`。VL-1.8 得分为 **0.868**，次高得分为 0.703，VL-1.6 得分为 0.582。

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/cmlocrbench.png" alt="CMLOCRBench 八种少数民族文字的整页 OCR 得分" width="800" loading="lazy" />
</div>

### 推理吞吐量

服务使用异步推理流水线和批量视觉编码。单张 NVIDIA A100 80 GB 上处理 1,651 张预渲染页面，并发数为 16、100 和 160 时分别达到 **3.22、3.87 和 4.34 页/秒**。耗时覆盖读图、请求传输、推理、后处理组装和结果输出。PDF 渲染、服务启动和预热在计时范围之外，所有后端均关闭前缀缓存和多模态预处理缓存。

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/inference_performance.png" alt="单张 A100 80 GB 在三个并发级别的端到端推理吞吐量" width="800" loading="lazy" />
</div>

### 多页文档后处理

| MPDocBench 后处理方案 | 得分 ↑ | 耗时（ms/页）↓ |
| --- | ---: | ---: |
| 直接拼接页面 | 79.02 | 0.136 |
| PaddleOCR-VL-1.6 多页后处理 | 82.23 | 0.515 |
| MinerU-Popo | 85.22 | 1,230.20 |
| PaddleOCR-VL-1.8 多页后处理 | **87.80** | 51.28 |

四种方案使用相同的 VL-1.8 单页解析结果。耗时只记录多页后处理，MPDocBench 的文档平均为 7.46 页。

## 可视化案例

### 版面分析

**页面方向和透视矫正**

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/case_rectification.jpg" alt="不同方向和透视形变页面的矫正示例" width="800" loading="lazy" />
</div>

**PP-DocLayoutV3 和 PP-DocLayoutV4 的版面检测**

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/case_layout_detection.jpg" alt="V3 和 V4 在复杂页面上的版面检测对比" width="800" loading="lazy" />
</div>

**PP-DocLayoutV3 和 PP-DocLayoutV4 的阅读顺序**

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/case_reading_order.jpg" alt="V3 和 V4 在复杂版式中的阅读顺序对比" width="800" loading="lazy" />
</div>

### 跨页表格与忠实转写

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/case_cross_page_table.jpg" alt="跨页表格合并示例" width="800" loading="lazy" />
</div>

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/case_faithful_spelling.jpg" alt="照录原文拼写的示例" width="800" loading="lazy" />
</div>

### 少数民族文字与古籍

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/case_yi_prose.jpg" alt="凉山规范彝文识别示例" width="800" loading="lazy" />
</div>

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/case_mongolian_vertical.jpg" alt="传统蒙古文竖排识别示例" width="800" loading="lazy" />
</div>

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/case_ancient_zhouyi.jpg" alt="古籍周易识别示例" width="800" loading="lazy" />
</div>

### 公式与复杂表格

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/case_formula.jpg" alt="公式识别示例" width="800" loading="lazy" />
</div>

<div align="center">
<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/a6882b5b65d8026d1a8afcd6a56aa70a71deb924/images/paddleocr_vl_1_8/case_complex_table.jpg" alt="复杂表格结构识别示例" width="800" loading="lazy" />
</div>

## 引用

[PaddleOCR-VL-1.8 技术报告（arXiv:2612.04209）](https://arxiv.org/abs/2612.04209)

```bibtex
@misc{cui2026paddleocrvl18higheraccuracyfaster,
      title={PaddleOCR-VL-1.8: Higher Accuracy, Faster Inference and Broader Language Coverage for Document Parsing},
      author={Cheng Cui and Zhichao Liu and Yubo Zhang and Mengjie Wang and Jiyu Zhuang and Yizhan Huang and Changda Zhou and Yannian Fu and Qunyi Xie and Xiaolong Ma and Hongbin Zhang and Yi Yang and Lei Jia},
      year={2026},
      eprint={2612.04209},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.04209},
}
```
