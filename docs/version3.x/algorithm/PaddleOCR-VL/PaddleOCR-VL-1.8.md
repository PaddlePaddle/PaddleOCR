---
comments: true
---

# PaddleOCR-VL-1.8 简介

PaddleOCR 3.8.0 默认使用 PaddleOCR-VL-1.8 解析文档。产线先用 PP-DocLayoutV4 检测版面元素并确定阅读顺序，再用 PaddleOCR-VL-1.8-0.9B 识别各区域，输出 Markdown 或 JSON。

## 本地使用

PaddleOCR 3.8.0 的 Python 下限为 3.9，依赖 PaddleX 3.8.x。安装方法见[安装指南](../../installation.md)。

```python
from paddleocr import PaddleOCRVL

pipeline = PaddleOCRVL(pipeline_version="v1.8")
pages = list(pipeline.predict("document.pdf"))
for page in pipeline.restructure_pages(pages):
    page.save_to_markdown(save_path="output")
```

版面形变矫正可以通过 `use_layout_deform=True` 启用，默认关闭。需要沿用旧版产线时，可以设置 `pipeline_version="v1.6"`。使用说明见 [PaddleOCR-VL 教程](../../pipeline_usage/PaddleOCR-VL.md)。

处理两页或更多页面时，`restructure_pages()` 在开启跨页表格合并和标题层级重排时使用多页后处理。首次调用会从 BOS 下载模型。离线 Python 环境可以先下载并解压[后处理模型包](https://paddle-model-ecology.bj.bcebos.com/paddlex/PaddleX3.0/doc_postprocess/PaddleOCR-VL-1.8-doc-postprocess-models.tar.gz)，再将 `PADDLEX_DOC_POSTPROCESS_MODELS` 指向包含 `bundle.json` 的目录。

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
