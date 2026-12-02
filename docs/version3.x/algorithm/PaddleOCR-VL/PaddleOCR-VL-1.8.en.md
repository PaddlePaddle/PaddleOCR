---
comments: true
---

# PaddleOCR-VL-1.8 Introduction

PaddleOCR 3.8.0 uses PaddleOCR-VL-1.8 for document parsing by default. The pipeline uses PP-DocLayoutV4 to detect layout regions and establish reading order. PaddleOCR-VL-1.8-0.9B recognizes the regions. The pipeline assembles the results as Markdown or JSON.

## Local inference

PaddleOCR 3.8.0 requires Python 3.9 or later and PaddleX 3.8.x. See the [installation guide](../../installation.en.md).

```python
from paddleocr import PaddleOCRVL

pipeline = PaddleOCRVL(pipeline_version="v1.8")
pages = list(pipeline.predict("document.pdf"))
for page in pipeline.restructure_pages(pages):
    page.save_to_markdown(save_path="output")
```

Layout deformation correction is off by default. Set `use_layout_deform=True` to enable it. Set `pipeline_version="v1.6"` to use the previous pipeline. See the [PaddleOCR-VL tutorial](../../pipeline_usage/PaddleOCR-VL.en.md).

For two or more pages, `restructure_pages()` runs document post-processing when cross-page table merging and heading releveling are enabled. The first call downloads the models from BOS. For offline Python use, download and extract the [post-processing model bundle](https://paddle-model-ecology.bj.bcebos.com/paddlex/PaddleX3.0/doc_postprocess/PaddleOCR-VL-1.8-doc-postprocess-models.tar.gz), then set `PADDLEX_DOC_POSTPROCESS_MODELS` to the directory containing `bundle.json`.

## 3.8 deployment images

Use the `ccr-2vdh3abv-pub.cnc.bj.baidubce.com` registry. Select the 3.8 tags that match your deployment.

| Component | Image repository | Online tag | Offline tag |
| --- | --- | --- | --- |
| Standard NVIDIA pipeline | `paddlepaddle/paddleocr-vl` | `paddleocr3.8-nvidia-gpu` | `paddleocr3.8-nvidia-gpu-offline` |
| SM120 pipeline (compute capability 12.0) | `paddlepaddle/paddleocr-vl` | `paddleocr3.8-nvidia-gpu-sm120` | `paddleocr3.8-nvidia-gpu-sm120-offline` |
| Shared vLLM 0.19.0 server | `paddlepaddle/paddleocr-genai-vllm-server` | `paddleocr3.8-nvidia-gpu-vllm0.19.0` | `paddleocr3.8-nvidia-gpu-vllm0.19.0-offline` |

The standard NVIDIA and SM120 pipelines share the VLM server images. Online deployments download the models from BOS. The offline pipeline images include PP-DocLayoutV4 and the document post-processing models. The offline VLM image includes the recognition model. See the [standard NVIDIA tutorial](../../pipeline_usage/PaddleOCR-VL.en.md) and the [SM120 tutorial](../../pipeline_usage/PaddleOCR-VL-NVIDIA-Blackwell.en.md).

To serve the VLM with the standalone PaddleX CLI, use `paddlepaddle/paddlex-genai-vllm-server:paddlex3.8-vllm0.19.0`.

## High-stability serving (HPS)

For VL-1.8, use `paddlex/hps:paddlex3.8-gpu` or `paddlex/hps:paddlex3.8-cpu` with the [3.8 VL-1.8 HPS SDK](https://paddle-model-ecology.bj.bcebos.com/paddlex/PaddleX3.0/deploy/paddlex_hps/public/sdks/v3.8/paddlex_hps_PaddleOCR-VL-1.8_sdk.tar.gz) and the vLLM server image listed above. The CPU base runs the Triton pipeline on the CPU. The VLM server still requires an NVIDIA GPU.

The VL-1.8 HPS Compose configuration starts two vLLM HTTP frontends. For multi-page documents, call `/restructure-pages` or set `restructurePages` in a `/layout-parsing` request. Enable `mergeTables` and `relevelTitles` to run document post-processing. See the [HPS deployment guide](https://github.com/PaddlePaddle/PaddleOCR/blob/{{PADDLEOCR_GITHUB_REF}}/deploy/paddleocr_vl_docker/hps/README_en.md) for startup commands, ports, and example requests.

End-to-end verification of the 3.8 images covered HPS CPU and GPU configurations on A100 and standard NVIDIA online and offline deployments on a 32 GB V100. For HPS, check that the driver supports both the Triton pipeline and vLLM containers.
