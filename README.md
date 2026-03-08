# vLLM Offline Inference Framework

Welcome to the **vLLM Offline Inference Framework**! 🚀

A production-ready, CLI-driven Python framework for **large-scale offline LLM inference** built on top of the blazingly fast [vLLM](https://github.com/vllm-project/vllm) engine. It abstracts away complex multiprocessing, GPU isolation, and prompt formatting so you can focus on generating text at scale — whether you're processing 100 records or 10 million.

---

## 🤔 Why This Framework?

Running batch inference at scale typically involves painful boilerplate: partitioning datasets across GPUs, managing `CUDA_VISIBLE_DEVICES`, formatting chat prompts correctly per model, and aggregating results back into a single file. **This framework handles all of that for you.**

| Pain Point | How This Framework Solves It |
|---|---|
| Manual GPU isolation & multiprocessing | Automatic `CUDA_VISIBLE_DEVICES` management per worker |
| Different prompt formats per model | Uses HuggingFace `apply_chat_template` automatically |
| Model too large for one GPU | Built-in tensor parallelism mode via vLLM |
| Complex vLLM parameter tuning | Single, declarative JSON config — no code changes needed |
| Scattered output files from parallel workers | Auto-aggregated, sorted output in your format of choice |

**Target Hardware:** Optimized for multi-GPU nodes (e.g., AWS `p4d.24xlarge` with 8× A100 40GB/80GB GPUs), but works on any CUDA-capable system with one or more GPUs.

---

## 📁 Project Structure

```
vllm_inference/
├── run_inference.py                        # Main entry point — the only file you run
├── configs/
│   └── example_vllm_config.json            # Example vLLM config (engine + sampling params)
├── prompts/
│   └── example_system_prompt.txt           # Example system prompt
└── README.md                               # This file
```

You only need to interact with three things:
1. **`run_inference.py`** — the CLI entry point
2. **A config file** (optional) — to fine-tune vLLM behavior
3. **A system prompt file** — your instructions to the model

---

## 🛠️ Prerequisites

### System Requirements
- **Python** 3.8+
- **CUDA** 11.8+ (with compatible NVIDIA drivers)
- **GPU(s)** with sufficient VRAM for your target model

### Python Dependencies

```bash
pip install vllm transformers pandas pyarrow numpy
```

> [!NOTE]
> The `vllm` package includes PyTorch with CUDA support. If you have a specific PyTorch version requirement, install it first before installing vLLM. See [vLLM's installation guide](https://docs.vllm.ai/en/latest/getting_started/installation.html) for details.

### Model Access
- Models are loaded from [HuggingFace Hub](https://huggingface.co/models) by default. Make sure you have access to the model you want to use (some models require accepting a license agreement on the HuggingFace website).
- You can also point `--model` to a local path with pre-downloaded weights.

---

## 📦 Input Data Format

Your input dataset (`.jsonl` or `.parquet`) **must** contain these two columns:

| Column | Type | Description |
|---|---|---|
| `id` | any | A unique identifier per record. Used to maintain record order in the output. |
| `user_prompt` | string | The user prompt/question to send to the model. |

Additional columns are allowed but will be ignored during inference. The `id` column is preserved in the output so you can easily join results back with your original data.

**Example `data.jsonl`:**
```json
{"id": 1, "user_prompt": "What is the difference between data and tensor parallelism?"}
{"id": 2, "user_prompt": "Explain gradient descent simply."}
{"id": 3, "user_prompt": "Write a Python function that calculates fibonacci numbers."}
```

**Example `data.parquet`:**  
Any Parquet file with `id` and `user_prompt` columns works. You can create one from a CSV or DataFrame:
```python
import pandas as pd
df = pd.read_csv("my_data.csv")              # must have 'id' and 'user_prompt' columns
df.to_parquet("data.parquet", index=False)
```

---

## 🚀 Quick Start — End-to-End Walkthrough

Here's a complete example from preparing your data to getting results:

### Step 1: Prepare Your Input Data

Create a file called `data.jsonl` with your prompts:
```json
{"id": 1, "user_prompt": "What is machine learning?"}
{"id": 2, "user_prompt": "Explain the theory of relativity in simple terms."}
{"id": 3, "user_prompt": "Write a haiku about programming."}
```

### Step 2: Write Your System Prompt

Create a file (e.g., `prompts/my_system_prompt.txt`) with your system-level instructions:
```
You are a helpful, accurate, and concise AI assistant. Answer the user's question clearly and directly. If you are unsure, say so rather than guessing.
```

> [!TIP]
> The system prompt is the "personality" and instruction set for the model, applied consistently to every record. Think of it like a global instruction that shapes *how* the model answers, while each `user_prompt` provides *what* to answer.

### Step 3: (Optional) Create a Config File

Copy and modify the example config to tune generation behavior:
```bash
cp configs/example_vllm_config.json configs/my_config.json
```

Or run without a config — the framework (and vLLM) will use sensible defaults.

### Step 4: Run Inference

```bash
python run_inference.py \
    --input data.jsonl \
    --system-prompt-path prompts/my_system_prompt.txt \
    --output-dir ./results \
    --output-format parquet \
    --mode data \
    --num-gpus 8 \
    --model Qwen/Qwen2.5-7B-Instruct \
    --vllm-config configs/my_config.json
```

### Step 5: Inspect Your Results

```python
import pandas as pd
df = pd.read_parquet("results/inference_results_data_20250307_143052.parquet")
print(df.head())
#    id                                     generated_text
# 0   1  Machine learning is a subset of artificial int...
# 1   2  The theory of relativity, developed by Albert ...
# 2   3  Bugs in the code,\nDebugging through the night...
```

---

## ⚡ Choosing a Parallelism Mode

This framework supports two parallelism strategies. Choosing the right one depends on your **model size** and **available VRAM per GPU**.

### Decision Guide

```
Does your model fit in a single GPU's VRAM?
│
├── YES → Use Data Parallelism (--mode data)
│         Maximum throughput: N independent workers = ~N× throughput
│
└── NO  → Use Tensor Parallelism (--mode tensor)
          Splits model weights across GPUs so large models can run
```

### Mode Comparison

| | Data Parallelism (`--mode data`) | Tensor Parallelism (`--mode tensor`) |
|---|---|---|
| **How it works** | Splits the *dataset* across N GPUs. Each GPU loads its own copy of the model and processes its chunk independently. | Splits the *model* across N GPUs. A single vLLM engine shards the model weights using tensor parallelism. |
| **Best for** | Small-to-medium models (≤ 13B parameters on A100 80GB) | Large models (70B+) that don't fit on a single GPU |
| **Throughput** | ~N× linear scaling (near-perfect parallelism) | Limited by cross-GPU communication overhead |
| **VRAM usage** | Full model copy on each GPU | Model split across GPUs — each GPU holds 1/N of the weights |
| **Example** | 7B model on 8× A100 → 8 independent workers | 70B model on 8× A100 → single engine across all 8 GPUs |

### Data Parallelism Example

```bash
# Best for models that fit on a single GPU (e.g., 7B, 8B, 13B)
# Each GPU gets its own model copy + a chunk of your data
python run_inference.py \
    --input data.jsonl \
    --system-prompt-path prompts/example_system_prompt.txt \
    --output-dir ./results \
    --output-format parquet \
    --mode data \
    --num-gpus 8 \
    --model Qwen/Qwen2.5-7B-Instruct \
    --vllm-config configs/example_vllm_config.json
```

### Tensor Parallelism Example

```bash
# Required for models too large for a single GPU (e.g., 70B, 405B)
# A single vLLM engine shards the model across all GPUs
python run_inference.py \
    --input data.parquet \
    --system-prompt-path prompts/example_system_prompt.txt \
    --output-dir ./results \
    --output-format jsonl \
    --mode tensor \
    --num-gpus 8 \
    --model meta-llama/Meta-Llama-3-70B-Instruct \
    --vllm-config configs/example_vllm_config.json
```

---

## ⚙️ Configuration File (`--vllm-config`)

The optional JSON config file lets you precisely control vLLM's engine and generation behavior without modifying any code. It has two top-level keys:

```json
{
    "engine_args": {
        "gpu_memory_utilization": 0.90,
        "max_model_len": 4096,
        "dtype": "auto",
        "trust_remote_code": true,
        "__comment": "Keys starting with __ are treated as comments and ignored"
    },
    "sampling_params": {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 2048
    }
}
```

### `engine_args` — Controls vLLM's `LLM()` Constructor

These parameters control how the model is loaded and how memory/compute is allocated.

| Parameter | Default | Description |
|---|---|---|
| `gpu_memory_utilization` | `0.90` | Fraction of GPU memory vLLM is allowed to use (0.0–1.0). Lower this if you hit OOM. |
| `max_model_len` | auto | Maximum sequence length (input + output). Set explicitly to limit VRAM usage. |
| `dtype` | `"auto"` | Weight data type. `"auto"` picks the model's native dtype. Use `"float16"` or `"bfloat16"` explicitly if needed. |
| `trust_remote_code` | `true` | Allow executing custom model code from HuggingFace (required by some models like Qwen). |
| `enforce_eager` | `false` | Disable CUDA graph optimization. Set `true` for debugging or if you hit graph-related issues. |
| `seed` | `42` | Random seed for reproducibility. |
| `quantization` | `null` | Quantization method (e.g., `"awq"`, `"gptq"`). `null` means no quantization. |

### `sampling_params` — Controls vLLM's `SamplingParams()`

These parameters control how text is generated (sampling strategy, length limits, penalties).

| Parameter | Default | Description |
|---|---|---|
| `temperature` | `0.7` | Controls randomness. `0.0` = deterministic (greedy), `1.0` = maximum randomness. |
| `top_p` | `0.9` | Nucleus sampling threshold. Only tokens in the top-p probability mass are considered. |
| `top_k` | `-1` | Top-k sampling. `-1` disables it (all tokens considered). |
| `max_tokens` | `2048` | Maximum number of tokens to generate per prompt. |
| `repetition_penalty` | `1.0` | Penalizes repeated tokens. `> 1.0` discourages repetition. |
| `presence_penalty` | `0.0` | Penalizes tokens that have appeared at all. |
| `frequency_penalty` | `0.0` | Penalizes tokens proportional to their frequency. |
| `stop` | `null` | List of strings that trigger generation to stop (e.g., `["\n\n", "END"]`). |

> [!TIP]
> - Any key with a `null` value is automatically stripped, letting vLLM use its own defaults.
> - Keys starting with `__` or named `_comment` are treated as inline comments and ignored — useful for documenting your config.
> - See [`configs/example_vllm_config.json`](configs/example_vllm_config.json) for a comprehensive example with all available parameters organized by category.

---

## 📤 Output Format

Results are written to a single file in `--output-dir` with a timestamped filename:

```
<output-dir>/inference_results_<mode>_<YYYYMMDD_HHMMSS>.<ext>
```

For example: `results/inference_results_data_20250307_143052.parquet`

The output contains two columns:

| Column | Type | Description |
|---|---|---|
| `id` | same as input | The original record ID from your input data |
| `generated_text` | string | The model's generated response |

Results are **sorted by `id`** regardless of which worker processed them, ensuring deterministic output order.

### Supported Formats

| Format | Flag | Best For |
|---|---|---|
| **Parquet** | `--output-format parquet` | Large datasets, columnar analytics, Apache Spark / pandas workflows |
| **JSONL** | `--output-format jsonl` | Line-by-line processing, streaming pipelines, easy inspection |
| **CSV** | `--output-format csv` | Quick inspection in Excel or Google Sheets |

---

## 💻 CLI Reference

```bash
python run_inference.py [OPTIONS]
```

### Required Arguments

| Flag | Description |
|---|---|
| `--input` | Path to input data file (`.jsonl` or `.parquet`). Must contain `id` and `user_prompt` columns. |
| `--system-prompt-path` | Path to a `.txt` file containing the system prompt. |
| `--output-dir` | Directory where the output file will be written. Created automatically if it doesn't exist. |

### Optional Arguments

| Flag | Default | Description |
|---|---|---|
| `--output-format` | `parquet` | Output file format: `parquet`, `jsonl`, or `csv`. |
| `--mode` | `data` | Parallelism strategy: `data` (one model per GPU) or `tensor` (one model across all GPUs). |
| `--num-gpus` | `8` | Number of GPUs to use. For data mode, this sets the worker count; for tensor mode, this sets `tensor_parallel_size`. |
| `--model` | `Qwen/Qwen2.5-7B-Instruct` | HuggingFace model name (e.g., `meta-llama/Meta-Llama-3-8B-Instruct`) or absolute path to local model weights. |
| `--vllm-config` | None | Path to a JSON config file with `engine_args` and `sampling_params`. Omit to use vLLM defaults. |
| `--log-level` | `INFO` | Logging verbosity: `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`. |

---

## 🔍 Architecture Overview

The framework follows a straightforward 7-stage pipeline:

1. **Parse CLI arguments** — validate inputs
2. **Set up structured logging** — per-worker log lines in data-parallel mode
3. **Load data** — read `.jsonl` or `.parquet`, validate required columns
4. **Load system prompt** — read your `.txt` system prompt file
5. **Load vLLM config** — parse the JSON config, strip comments and nulls
6. **Run inference** — either data-parallel (multiprocessing) or tensor-parallel (single engine)
7. **Aggregate & write** — merge all results, sort by `id`, write to disk

```mermaid
flowchart TD
    A[Input Data .jsonl/.parquet] --> B(load_data)
    B -->|Validates 'id' & 'user_prompt'| C(load_system_prompt)
    C --> Mode{Parallelism Mode}
    
    Mode -->|mode=data| D[Dataset Partitioning]
    D --> E1[GPU 0 Worker]
    D --> E2[GPU 1 Worker]
    D --> E3[GPU N Worker]
    
    E1 --> G((Aggregate Results))
    E2 --> G
    E3 --> G
    
    Mode -->|mode=tensor| F1[Format Prompts - Main Process]
    F1 --> F2[Single vLLM Engine\nSpans N GPUs]
    F2 --> G
    
    G --> H(Write Output .parquet/.jsonl/.csv)
```

### How Data Parallelism Works Under the Hood

1. The main process reads your data and partitions it into N equal chunks.
2. It resolves real GPU IDs (respecting any existing `CUDA_VISIBLE_DEVICES`).
3. N worker processes are spawned using Python's `multiprocessing` with the `"spawn"` start method (required for CUDA safety).
4. Each worker sets `CUDA_VISIBLE_DEVICES` to its assigned GPU, loads its own tokenizer and vLLM engine, formats prompts via `apply_chat_template`, and runs inference independently.
5. Results from all workers are collected and aggregated into a single output file.

### How Tensor Parallelism Works Under the Hood

1. The main process reads your data and formats **all** prompts using the tokenizer.
2. A single vLLM `LLM()` instance is created with `tensor_parallel_size=N`, which automatically shards the model weights across N GPUs.
3. All prompts are passed to this single engine for batch generation.
4. Results are written to the output file.

---

## ⚠️ Troubleshooting & Tips

### CUDA Out of Memory (OOM)

If you see `CUDA out of memory` errors:

1. **Lower `gpu_memory_utilization`** in your config (e.g., from `0.90` to `0.80`):
   ```json
   { "engine_args": { "gpu_memory_utilization": 0.80 } }
   ```
2. **Reduce `max_model_len`** to limit the maximum sequence length:
   ```json
   { "engine_args": { "max_model_len": 2048 } }
   ```
3. **Switch to tensor parallelism** (`--mode tensor`) to split the model across multiple GPUs.
4. **Use a quantized model** (e.g., GPTQ or AWQ variant) and set `"quantization": "gptq"` in `engine_args`.

### Slow Startup

- First-time runs download model weights from HuggingFace (can be 10-30GB+). Subsequent runs use the cached version.
- Set `"enforce_eager": true` in `engine_args` to skip CUDA graph compilation at the cost of slightly lower runtime throughput.

### CUDA / GPU Visibility

- The framework automatically respects existing `CUDA_VISIBLE_DEVICES` environment variables. If you limit the script to specific GPUs (e.g., `export CUDA_VISIBLE_DEVICES=4,5`), running with `--num-gpus 2` will safely map to those exact physical devices.
- Make sure `--num-gpus` does not exceed the number of GPUs visible to the process.

### HuggingFace Authentication

Some models (e.g., Meta Llama) require accepting a license on the HuggingFace website. After accepting:
```bash
# Login to HuggingFace (one-time setup)
huggingface-cli login
```

### Debugging

- Run with `--log-level DEBUG` for verbose output, including the full config and per-prompt formatting details.
- In data-parallel mode, each worker emits structured log lines prefixed with `Worker-<id>` for easy filtering:
  ```
  2025-03-07 14:30:52 | INFO     | Worker-0  | Starting on GPU 0 with 1250 prompts
  2025-03-07 14:30:52 | INFO     | Worker-1  | Starting on GPU 1 with 1250 prompts
  ```

---
