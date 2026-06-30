<div align="center">
  <picture>
      <img src="./assets/logo.png" width="100%">
  </picture>
</div>

<hr>

<div align="center" style="line-height: 1;">

[![MODELS](https://img.shields.io/badge/Models-5EDDD2?style=for-the-badge&logo=huggingface&logoColor=ffffff&labelColor)](https://huggingface.co/Alibaba-NLP/Tongyi-DeepResearch-30B-A3B)
[![GITHUB](https://img.shields.io/badge/Github-24292F?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Alibaba-NLP/DeepResearch)
[![Blog](https://img.shields.io/badge/Blog-4285F4?style=for-the-badge&logo=google-chrome&logoColor=white)](https://tongyi-agent.github.io/blog/introducing-tongyi-deep-research/)
[![Paper](https://img.shields.io/badge/Paper-red?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/pdf/2510.24701)

</div>
<p align="center">
<p align="center">
🤗 <a href="https://huggingface.co/Alibaba-NLP/Tongyi-DeepResearch-30B-A3B" target="_blank">HuggingFace</a> ｜
<img src="./assets/tongyi.png" width="14px" style="display:inline;"> <a href="https://modelscope.cn/models/iic/Tongyi-DeepResearch-30B-A3B" target="_blank">ModelScope</a> | 💬 <a href="./assets/wechat_new.jpg">WeChat(微信)</a> | 📰 <a href="https://tongyi-agent.github.io/blog/introducing-tongyi-deep-research/">Blog</a> | 📑 <a href="https://arxiv.org/pdf/2510.24701">Paper</a>

<p align="center">
<a href="https://trendshift.io/repositories/14895" target="_blank"><img src="https://trendshift.io/api/badge/repositories/14895" alt="Alibaba-NLP%2FDeepResearch | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>

👏 Welcome to try Tongyi DeepResearch via our **[<img src="./assets/tongyi.png" width="14px" style="display:inline;"> Modelscope online demo](https://www.modelscope.cn/studios/jialongwu/Tongyi-DeepResearch)** or **[🤗 Huggingface online demo](https://huggingface.co/spaces/Alibaba-NLP/Tongyi-DeepResearch)** or <img src="./WebAgent/assets/aliyun.png" width="14px" style="display:inline;"> **[bailian service](https://bailian.console.aliyun.com/?spm=a2ty02.31808181.d_app-market.1.6c4974a1tFmoFc&tab=app#/app/app-market/deep-search/)**!

> [!NOTE]
> This repository is maintained as an API-only runtime. Configure OpenAI-compatible endpoints in `.env` and run the supported package entrypoints from the repository root. Local model serving and local runner workflows remain in the tree for historical reference only and are deprecated.

# Introduction

We present <img src="./assets/tongyi.png" width="14px" style="display:inline;"> **Tongyi DeepResearch**, an agentic large language model featuring 30.5 billion total parameters, with only 3.3 billion activated per token. Developed by Tongyi Lab, the model is specifically designed for **long-horizon, deep information-seeking** tasks. Tongyi DeepResearch demonstrates state-of-the-art performance across a range of agentic search benchmarks, including Humanity's Last Exam, BrowseComp, BrowseComp-ZH, WebWalkerQA,xbench-DeepSearch, FRAMES and SimpleQA.

> Tongyi DeepResearch builds upon our previous work on the <img src="./assets/tongyi.png" width="14px" style="display:inline;"> [WebAgent](./WebAgent/) project.

More details can be found in our 📰&nbsp;<a href="https://tongyi-agent.github.io/blog/introducing-tongyi-deep-research/">Tech Blog</a>.

<p align="center">
  <img width="100%" src="./assets/performance.png">
</p>

## Features

- ⚙️ **Fully automated synthetic data generation pipeline**: We design a highly scalable data synthesis pipeline, which is fully automatic and empowers agentic pre-training, supervised fine-tuning, and reinforcement learning.
- 🔄 **Large-scale continual pre-training on agentic data**: Leveraging diverse, high-quality agentic interaction data to extend model capabilities, maintain freshness, and strengthen reasoning performance.
- 🔁 **End-to-end reinforcement learning**: We employ a strictly on-policy RL approach based on a customized Group Relative Policy Optimization framework, with token-level policy gradients, leave-one-out advantage estimation, and selective filtering of negative samples to stabilize training in a non‑stationary environment.
- 🤖 **Agent Inference Paradigm Compatibility**: At inference, Tongyi DeepResearch is compatible with two inference paradigms: ReAct, for rigorously evaluating the model's core intrinsic abilities, and an IterResearch-based 'Heavy' mode, which uses a test-time scaling strategy to unlock the model's maximum performance ceiling.

# Model Download

You can directly download the model by following the links below.

|            Model            |                                                                           Download Links                                                                           | Model Size | Context Length |
| :-------------------------: | :----------------------------------------------------------------------------------------------------------------------------------------------------------------: | :--------: | :------------: |
| Tongyi-DeepResearch-30B-A3B | [🤗 HuggingFace](https://huggingface.co/Alibaba-NLP/Tongyi-DeepResearch-30B-A3B)<br> [🤖 ModelScope](https://modelscope.cn/models/iic/Tongyi-DeepResearch-30B-A3B) |  30B-A3B   |      128K      |

# News

[2025/09/20]🚀 Tongyi-DeepResearch-30B-A3B is now on [OpenRouter](https://openrouter.ai/alibaba/tongyi-deepresearch-30b-a3b)! Follow the [Quick-start](https://github.com/Alibaba-NLP/DeepResearch?tab=readme-ov-file#6-you-can-use-openrouters-api-to-call-our-model) guide.

[2025/09/17]🔥 We have released **Tongyi-DeepResearch-30B-A3B**.

# Deep Research Benchmark Results

<p align="center">
  <img width="100%" src="./assets/benchmark.png">
</p>

## Quick Start

DeepResearch in this repository now assumes an API-only runtime. Configure OpenAI-compatible endpoints in `.env`, then run the service or batch entrypoints from the repository root. Local model serving is deprecated and unsupported.

### 1. Environment Setup

- Recommended Python version: **3.10.0** (using other versions may cause dependency issues).
- It is strongly advised to create an isolated environment using `conda` or `virtualenv`.

```bash
# Example with Conda
conda create -n react_infer_env python=3.10.0
conda activate react_infer_env
```

### 2. Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### 3. Environment Configuration and Prepare Evaluation Data

#### Environment Configuration

Configure your API keys and settings by copying the example environment file:

```bash
# Copy the example environment file
cp .env.example .env
```

Edit the `.env` file and provide your actual API keys and configuration values:

- **TAVILY_API_KEY**: Get your key from [Tavily](https://tavily.com/) for web search and academic search
- **JINA_API_KEYS**: Get your key from [Jina.ai](https://jina.ai/) for web page reading
- **MAIN_MODEL_BASE_URL / MAIN_MODEL_API_KEY / MAIN_MODEL_NAME**: OpenAI-compatible API settings for the primary reasoning model
- **API_KEY / API_BASE / SUMMARY_MODEL_NAME**: OpenAI-compatible API for page summarization from [OpenAI](https://platform.openai.com/) or another compatible provider
- **DASHSCOPE_API_KEY**: Get your key from [Dashscope](https://dashscope.aliyun.com/) for file parsing
- **SANDBOX_FUSION_ENDPOINT**: Python interpreter sandbox endpoints (see [SandboxFusion](https://github.com/bytedance/SandboxFusion))
- **TOKENIZER**: HuggingFace tokenizer ID used for token counting
- **DATASET**: Path to a JSON or JSONL input file for batch inference
- **OUTPUT_PATH**: Directory for saving batch results

> **Note**: The `.env` file is gitignored, so your secrets will not be committed to the repository.
>
> **Supported runtime**: API-only. Local model serving scripts remain for reference but are not part of the supported workflow.

#### Prepare Evaluation Data

The system supports two input file formats: **JSON** and **JSONL**.

#### Supported File Formats:

**Option 1: JSONL Format (recommended)**

- Create your data file with `.jsonl` extension (e.g., `my_questions.jsonl`)
- Each line must be a valid JSON object with `question` and `answer` keys:
  ```json
  {"question": "What is the capital of France?", "answer": "Paris"}
  {"question": "Explain quantum computing", "answer": ""}
  ```

**Option 2: JSON Format**

- Create your data file with `.json` extension (e.g., `my_questions.json`)
- File must contain a JSON array of objects, each with `question` and `answer` keys:
  ```json
  [
    { "question": "What is the capital of France?", "answer": "Paris" },
    { "question": "Explain quantum computing", "answer": "" }
  ]
  ```

**Important Note:** The `answer` field contains the **ground truth/reference answer** used for evaluation. The system generates its own responses to the questions, and these reference answers are used to automatically judge the quality of the generated responses during benchmark evaluation.

#### File References for Document Processing:

- If using the _file parser_ tool, **prepend the filename to the `question` field**
- Place referenced files in `eval_data/file_corpus/` directory
- Example: `{"question": "(Uploaded 1 file: ['report.pdf'])\n\nWhat are the key findings?", "answer": "..."}`

#### File Organization:

```
project_root/
├── eval_data/
│   ├── my_questions.jsonl          # Your evaluation data
│   └── file_corpus/                # Referenced documents
│       ├── report.pdf
│       └── data.xlsx
```

### 4. Run the Supported Entry Points

Start the API server:

```bash
python -m inference.api_server
```

By default the API server listens on `http://localhost:12123`.

Run batch inference:

```bash
bash inference/run_cloud_infer.sh
```

On Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File inference/run_cloud_infer.ps1
```

The cloud wrapper scripts now execute `python -m inference.run_multi_react` under the hood.

---

With these steps, you can prepare the environment, configure the dataset, and run the supported API-only workflow. For more details, consult the docs in [inference](./inference/) or open an issue.

### 5. Sync Response Bundles

`POST /api/v1/research/sync` returns the legacy plain-text fields and the richer bundle fields together.

- `prediction` stays as the backward-compatible plain-text answer used by existing batch evaluators.
- `report_bundle.primary_report_type` identifies which report should be treated as the canonical answer.
- `report_bundle.reports` contains the bundled reports generated for the query. Simple questions usually return `primary_analyst` and `executive_brief`; more complex or decision-oriented questions may also include `research_dossier`, `source_appendix`, and `action_memo`.
- The bundle is currently route-aware, but not yet report-specialized: each emitted report section reuses the same answer text for `body_markdown`, and `summary` is just an excerpt of that answer.
- `source_index` provides the normalized source list referenced by `source_ids` in each bundled report.
- `confidence` is a coarse run-level confidence signal derived from the extracted evidence ledger.

Example request:

```bash
curl -X POST http://localhost:12123/api/v1/research/sync \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "What is DeepResearch?"
      }
    ]
  }'
```

Example response:

```json
{
  "question": "What is DeepResearch?",
  "answer": "DeepResearch is an API-driven research agent.",
  "prediction": "DeepResearch is an API-driven research agent.",
  "termination": "completed",
  "rounds": 2,
  "error": null,
  "report_bundle": {
    "primary_report_type": "primary_analyst",
    "reports": [
      {
        "type": "primary_analyst",
        "title": "Primary Analyst",
        "summary": "DeepResearch is an API-driven research agent.",
        "body_markdown": "DeepResearch is an API-driven research agent.",
        "source_ids": ["src_1"]
      },
      {
        "type": "executive_brief",
        "title": "Executive Brief",
        "summary": "DeepResearch is an API-driven research agent.",
        "body_markdown": "DeepResearch is an API-driven research agent.",
        "source_ids": ["src_1"]
      }
    ]
  },
  "source_index": [
    {
      "source_id": "src_1",
      "title": "Example source",
      "locator": "https://example.com/deepresearch",
      "source_type": "web"
    }
  ],
  "confidence": "moderate"
}
```

This example uses a simple query, so the bundle contains the current two-report shape. More complex queries may add more report types, but those additional sections still reuse the same answer-derived text today.

### 6. Streaming Bundle Events

`POST /api/v1/research` still streams newline-delimited JSON, but the stream now ends with a machine-readable `bundle_completed` event whenever a report bundle is available.

Example event sequence for a simple query:

```json
{"type":"text","text":"[Status] Starting research..."}
{"type":"tool","tool":"search","args":{"query":["What is DeepResearch?"]}}
{"type":"text","text":"[Tool Result] Found product overview material."}
{"type":"text","text":"DeepResearch is an API-driven research agent.","is_answer":true}
{"type":"bundle_completed","prediction":"DeepResearch is an API-driven research agent.","termination":"completed","report_bundle":{"primary_report_type":"primary_analyst","reports":[{"type":"primary_analyst","title":"Primary Analyst","summary":"DeepResearch is an API-driven research agent.","body_markdown":"DeepResearch is an API-driven research agent.","source_ids":["src_1"]},{"type":"executive_brief","title":"Executive Brief","summary":"DeepResearch is an API-driven research agent.","body_markdown":"DeepResearch is an API-driven research agent.","source_ids":["src_1"]}]},"source_index":[{"source_id":"src_1","title":"Example source","locator":"https://example.com/deepresearch","source_type":"web"}],"confidence":"moderate","is_final":true}
```

The final answer is still emitted as a text event with `is_answer: true`; `bundle_completed` adds the structured bundle payload for downstream clients and now carries `termination` plus `is_final: true` for machine-readable completion handling. For more complex queries, the `reports` array can contain more entries, but their bodies are still answer-derived rather than independently synthesized today.

### 7. You can use OpenRouter's API to call our model

Tongyi-DeepResearch-30B-A3B is now available at [OpenRouter](https://openrouter.ai/alibaba/tongyi-deepresearch-30b-a3b). You can run the inference without any GPUs.

Set the following values in `.env` instead of modifying source files:

- `MAIN_MODEL_BASE_URL=https://openrouter.ai/api/v1`
- `MAIN_MODEL_API_KEY=<your OpenRouter key>`
- `MAIN_MODEL_NAME=alibaba/tongyi-deepresearch-30b-a3b`

Then run `python -m inference.api_server` or `bash inference/run_cloud_infer.sh`.

## Benchmark Evaluation

We provide benchmark evaluation scripts for various datasets. Please refer to the [evaluation scripts](./evaluation/) directory for more details.

## FAQ

Please refer to the [FAQ](./FAQ.md) for more details.

## Deep Research Agent Family

<p align="center">
  <img width="100%" src="./assets/family17.png">
</p>

Tongyi DeepResearch also has an extensive deep research agent family. You can find more information in the following paper:

[1] [WebWalker: Benchmarking LLMs in Web Traversal](https://arxiv.org/pdf/2501.07572) (ACL 2025)<br>
[2] [WebDancer: Towards Autonomous Information Seeking Agency](https://arxiv.org/pdf/2505.22648) (NeurIPS 2025)<br>
[3] [WebSailor: Navigating Super-human Reasoning for Web Agent](https://arxiv.org/pdf/2507.02592)<br>
[4] [WebShaper: Agentically Data Synthesizing via Information-Seeking Formalization](https://arxiv.org/pdf/2507.15061)<br>
[5] [WebWatcher: Breaking New Frontier of Vision-Language Deep Research Agent](https://arxiv.org/pdf/2508.05748)<br>
[6] [WebResearcher: Unleashing unbounded reasoning capability in Long-Horizon Agents](https://arxiv.org/pdf/2509.13309)<br>
[7] [ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization](https://arxiv.org/pdf/2509.13313)<br>
[8] [WebWeaver: Structuring Web-Scale Evidence with Dynamic Outlines for Open-Ended Deep Research](https://arxiv.org/pdf/2509.13312)<br>
[9] [WebSailor-V2: Bridging the Chasm to Proprietary Agents via Synthetic Data and Scalable Reinforcement Learning](https://arxiv.org/pdf/2509.13305)<br>
[10] [Scaling Agents via Continual Pre-training](https://arxiv.org/pdf/2509.13310)<br>
[11] [Towards General Agentic Intelligence via Environment Scaling](https://arxiv.org/pdf/2509.13311)<br>
[12] [AgentFold: Long-Horizon Web Agents with Proactive Context Management](https://arxiv.org/pdf/2510.24699)<br>
[13] [WebLeaper: Empowering Efficient, Info-Rich Seeking for Web Agents](https://arxiv.org/pdf/2510.24697)<br>
[14] [BrowseConf: Confidence-Guided Test-Time Scaling for Web Agents](https://arxiv.org/pdf/2510.23458)<br>
[15] [Repurposing Synthetic Data for Fine-grained Search Agent Supervision](https://arxiv.org/pdf/2510.24694)<br>
[16] [ParallelMuse: Agentic Parallel Thinking for Deep Information Seeking](https://arxiv.org/pdf/2510.24698)<br>
[17] [AgentFrontier: Expanding the Capability Frontier of LLM Agents with ZPD-Guided Data Synthesis](https://arxiv.org/pdf/2510.24695)<br>
[18] [Nested Browser-Use Learning for Agentic Information Seeking](https://arxiv.org/pdf/2512.23647)<br>

## 🌟 Misc

<div align="center">

[![Star History Chart](https://api.star-history.com/svg?repos=Alibaba-NLP/DeepResearch&type=Date)](https://www.star-history.com/#Alibaba-NLP/DeepResearch&Date)

</div>

## 🚩 Talent Recruitment

🔥🔥🔥 We are hiring! Research intern positions are open (based in Hangzhou、Beijing、Shanghai)

📚 **Research Area**：Web Agent, Search Agent, Agent RL, MultiAgent RL, Agentic RAG

☎️ **Contact**：[yongjiang.jy@alibaba-inc.com]()

## Contact Information

For communications, please contact Yong Jiang (yongjiang.jy@alibaba-inc.com).

## Citation

```bibtex
@article{tongyidr,
  title={Tongyi DeepResearch Technical Report},
  author={Team, Tongyi DeepResearch and Li, Baixuan and Zhang, Bo and Zhang, Dingchu and Huang, Fei and Li, Guangyu and Chen, Guoxin and Yin, Huifeng and Wu, Jialong and Zhou, Jingren and others},
  journal={arXiv preprint arXiv:2510.24701},
  year={2025}
}
```
