#!/usr/bin/env python3
"""
vLLM Offline Inference Framework
=================================
A production-ready, CLI-driven framework for large-scale offline LLM inference.

Supports two execution modes:
  - Data Parallelism:   Max throughput via multiprocessing (1 GPU per worker)
  - Tensor Parallelism: Large model support via vLLM's native tensor parallelism

Target Hardware: AWS p4d.24xlarge (8x A100 40GB)
Target Model:   Qwen/Qwen2.5-7B-Instruct (or any HuggingFace model)

Usage:
    python run_inference.py \
        --input data.jsonl \
        --system-prompt-path prompts/system.txt \
        --output-dir ./results \
        --output-format parquet \
        --mode data \
        --num-gpus 8 \
        --model Qwen/Qwen2.5-7B-Instruct \
        --vllm-config configs/example_vllm_config.json
"""

import argparse
import json
import logging
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure structured logging with a consistent format.

    Args:
        level: Logging level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).

    Returns:
        Configured root logger instance.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger("vllm_inference")
    logger.setLevel(numeric_level)
    return logger


# ---------------------------------------------------------------------------
# CLI Argument Parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse and return command-line arguments.

    Returns:
        Parsed argument namespace with all CLI flags.
    """
    parser = argparse.ArgumentParser(
        description="vLLM Offline Inference Framework — turnkey batch inference engine.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Data parallelism (max throughput, 8 workers)
  python run_inference.py \\
      --input data.jsonl --system-prompt-path prompts/system.txt \\
      --output-dir ./results --output-format parquet \\
      --mode data --num-gpus 8 --model Qwen/Qwen2.5-7B-Instruct

  # Tensor parallelism (single large model across all GPUs)
  python run_inference.py \\
      --input data.parquet --system-prompt-path prompts/system.txt \\
      --output-dir ./results --output-format jsonl \\
      --mode tensor --num-gpus 8 --model Qwen/Qwen2.5-7B-Instruct \\
      --vllm-config configs/example_vllm_config.json
        """,
    )

    # --- Required arguments ---
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input data file (.jsonl or .parquet). Must contain 'id' and 'user_prompt' columns.",
    )
    parser.add_argument(
        "--system-prompt-path",
        type=str,
        required=True,
        help="Path to a .txt file containing the system prompt.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write the output file(s) to.",
    )

    # --- Optional arguments ---
    parser.add_argument(
        "--output-format",
        type=str,
        choices=["parquet", "jsonl", "csv"],
        default="parquet",
        help="Output file format (default: parquet).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["data", "tensor"],
        default="data",
        help="Parallelism mode: 'data' for data parallelism, 'tensor' for tensor parallelism (default: data).",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=8,
        help="Number of GPUs to use (default: 8).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="HuggingFace model name or path (default: Qwen/Qwen2.5-7B-Instruct).",
    )
    parser.add_argument(
        "--vllm-config",
        type=str,
        default=None,
        help="Path to a JSON config file with 'engine_args' and 'sampling_params' keys.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="INFO",
        help="Logging verbosity level (default: INFO).",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data Ingestion
# ---------------------------------------------------------------------------

def load_data(input_path: str) -> pd.DataFrame:
    """Load input data from a .jsonl or .parquet file.

    Validates that the required columns ('id' and 'user_prompt') are present.

    Args:
        input_path: Path to the input data file.

    Returns:
        A pandas DataFrame with at least 'id' and 'user_prompt' columns.

    Raises:
        FileNotFoundError: If the input file does not exist.
        ValueError: If the file format is unsupported or required columns are missing.
    """
    logger = logging.getLogger("vllm_inference.ingestion")
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        logger.info("Loading JSONL file: %s", input_path)
        df = pd.read_json(input_path, lines=True)
    elif suffix == ".parquet":
        logger.info("Loading Parquet file: %s", input_path)
        df = pd.read_parquet(input_path)
    else:
        raise ValueError(
            f"Unsupported input format '{suffix}'. Use .jsonl or .parquet."
        )

    # Validate required columns
    required_columns = {"id", "user_prompt"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Input data is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )
        
    if len(df) == 0:
        raise ValueError("Input data is empty.")

    logger.info("Loaded %d records from %s", len(df), path.name)
    return df


# ---------------------------------------------------------------------------
# System Prompt Loading
# ---------------------------------------------------------------------------

def load_system_prompt(prompt_path: str) -> str:
    """Read the system prompt from a plain text file.

    Args:
        prompt_path: Path to the .txt file containing the system prompt.

    Returns:
        The system prompt string.

    Raises:
        FileNotFoundError: If the prompt file does not exist.
    """
    logger = logging.getLogger("vllm_inference.prompt")
    path = Path(prompt_path)

    if not path.exists():
        raise FileNotFoundError(f"System prompt file not found: {prompt_path}")

    system_prompt = path.read_text(encoding="utf-8").strip()
    logger.info(
        "Loaded system prompt from %s (%d characters)", path.name, len(system_prompt)
    )
    return system_prompt


# ---------------------------------------------------------------------------
# vLLM Configuration Loading
# ---------------------------------------------------------------------------

def load_vllm_config(
    config_path: Optional[str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load and separate vLLM configuration from a JSON file.

    The JSON file should have two top-level keys:
      - "engine_args":     kwargs passed to vLLM's LLM() constructor
      - "sampling_params": kwargs passed to vLLM's SamplingParams()

    Keys starting with '__' or '_comment' are treated as inline comments and
    stripped automatically. Keys with null values are also removed so that
    vLLM defaults are used instead.

    Args:
        config_path: Path to the JSON config file, or None for defaults.

    Returns:
        A tuple of (engine_args_dict, sampling_params_dict).
    """
    logger = logging.getLogger("vllm_inference.config")
    engine_args: Dict[str, Any] = {}
    sampling_params: Dict[str, Any] = {}

    if config_path is None:
        logger.info("No vLLM config file provided; using default parameters.")
        return engine_args, sampling_params

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"vLLM config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)

    def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
        """Remove comment keys (__*  / _comment) and null values."""
        return {
            k: v
            for k, v in d.items()
            if not k.startswith("__") and k != "_comment" and v is not None
        }

    engine_args = _clean(config.get("engine_args", {}))
    sampling_params = _clean(config.get("sampling_params", {}))

    logger.info("Loaded vLLM config from %s", path.name)
    logger.info("  engine_args keys:     %s", list(engine_args.keys()))
    logger.info("  sampling_params keys: %s", list(sampling_params.keys()))
    logger.debug("  engine_args:     %s", engine_args)
    logger.debug("  sampling_params: %s", sampling_params)

    return engine_args, sampling_params


# ---------------------------------------------------------------------------
# Prompt Formatting
# ---------------------------------------------------------------------------

def format_prompts(
    df: pd.DataFrame,
    system_prompt: str,
    model_name: str,
) -> List[str]:
    """Format user prompts into model-ready chat strings using the tokenizer.

    Uses the HuggingFace tokenizer's `apply_chat_template` method to produce
    correctly formatted prompts for the target model (e.g., Qwen chat format).

    Args:
        df: DataFrame containing a 'user_prompt' column.
        system_prompt: The system-level instruction string.
        model_name: HuggingFace model name or path (used to load the tokenizer).

    Returns:
        A list of formatted prompt strings, one per row in the DataFrame.
    """
    logger = logging.getLogger("vllm_inference.formatting")
    from transformers import AutoTokenizer

    logger.info("Loading tokenizer for prompt formatting: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    formatted_prompts: List[str] = []
    for user_prompt in df["user_prompt"]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": str(user_prompt)},
        ]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        formatted_prompts.append(formatted)

    logger.info("Formatted %d prompts using chat template.", len(formatted_prompts))
    return formatted_prompts


# ---------------------------------------------------------------------------
# Inference — Tensor Parallelism Mode
# ---------------------------------------------------------------------------

def run_tensor_parallel(
    formatted_prompts: List[str],
    ids: List[Any],
    model_name: str,
    num_gpus: int,
    engine_args: Dict[str, Any],
    sampling_params_dict: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Run inference using vLLM's built-in tensor parallelism.

    A single LLM instance spans all GPUs via tensor_parallel_size.

    Args:
        formatted_prompts: Pre-formatted prompt strings.
        ids: Corresponding record IDs for each prompt.
        model_name: HuggingFace model name or path.
        num_gpus: Number of GPUs for tensor parallelism.
        engine_args: Additional kwargs for the LLM() constructor.
        sampling_params_dict: kwargs for SamplingParams().

    Returns:
        A list of dicts, each with 'id' and 'generated_text' keys.
    """
    logger = logging.getLogger("vllm_inference.tensor")
    from vllm import LLM, SamplingParams

    logger.info(
        "Initializing vLLM with tensor_parallel_size=%d for model %s",
        num_gpus,
        model_name,
    )

    sampling = SamplingParams(**sampling_params_dict)

    llm = LLM(
        model=model_name,
        tensor_parallel_size=num_gpus,
        **engine_args,
    )

    logger.info("Starting batch generation for %d prompts...", len(formatted_prompts))
    start_time = time.time()
    outputs = llm.generate(formatted_prompts, sampling)
    elapsed = time.time() - start_time

    logger.info(
        "Tensor-parallel generation complete: %d outputs in %.2fs (%.1f prompts/s)",
        len(outputs),
        elapsed,
        len(outputs) / elapsed if elapsed > 0 else 0,
    )

    results = []
    for record_id, output in zip(ids, outputs):
        generated_text = output.outputs[0].text if output.outputs else ""
        results.append({"id": record_id, "generated_text": generated_text})

    return results


# ---------------------------------------------------------------------------
# Inference — Data Parallelism Mode (Worker Function)
# ---------------------------------------------------------------------------

def _worker_fn(args: Tuple) -> List[Dict[str, Any]]:
    """Worker function for data-parallel inference.

    Each worker is assigned exclusive access to a single GPU via
    CUDA_VISIBLE_DEVICES and runs an independent vLLM LLM instance.

    This function is designed to be called via multiprocessing.Pool.

    Args:
        args: A tuple of (real_gpu_id, worker_id, ids_chunk, prompts_chunk, 
              system_prompt, model_name, engine_args, sampling_params_dict).

    Returns:
        A list of dicts, each with 'id' and 'generated_text' keys.
    """
    (
        real_gpu_id,
        worker_id,
        ids_chunk,
        prompts_chunk,
        system_prompt,
        model_name,
        engine_args,
        sampling_params_dict,
    ) = args

    if len(prompts_chunk) == 0:
        return []

    # --- GPU isolation: map worker to its actual system GPU ID ---
    os.environ["CUDA_VISIBLE_DEVICES"] = str(real_gpu_id)

    # Set up per-worker logging
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s | %(levelname)-8s | Worker-{worker_id:<2d} | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    logger = logging.getLogger(f"worker_{worker_id}")

    logger.info(
        "Starting on GPU %d with %d prompts", worker_id, len(prompts_chunk)
    )

    # --- Format prompts inside the worker (tokenizer per process) ---
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    formatted_prompts: List[str] = []
    for user_prompt in prompts_chunk:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": str(user_prompt)},
        ]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        formatted_prompts.append(formatted)

    logger.info("Formatted %d prompts.", len(formatted_prompts))

    # --- Initialize vLLM and run inference ---
    sampling = SamplingParams(**sampling_params_dict)

    logger.info("Initializing vLLM engine (single GPU)...")
    llm = LLM(
        model=model_name,
        tensor_parallel_size=1,
        **engine_args,
    )

    logger.info("Running batch generation...")
    start_time = time.time()
    outputs = llm.generate(formatted_prompts, sampling)
    elapsed = time.time() - start_time

    logger.info(
        "Generation complete: %d outputs in %.2fs (%.1f prompts/s)",
        len(outputs),
        elapsed,
        len(outputs) / elapsed if elapsed > 0 else 0,
    )

    results = []
    for record_id, output in zip(ids_chunk, outputs):
        generated_text = output.outputs[0].text if output.outputs else ""
        results.append({"id": record_id, "generated_text": generated_text})

    return results


# ---------------------------------------------------------------------------
# Inference — Data Parallelism Mode (Orchestrator)
# ---------------------------------------------------------------------------

def run_data_parallel(
    df: pd.DataFrame,
    system_prompt: str,
    model_name: str,
    num_gpus: int,
    engine_args: Dict[str, Any],
    sampling_params_dict: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Run inference using data parallelism with multiprocessing.

    Partitions the dataset into N chunks (one per GPU), spawns N worker
    processes, each with exclusive GPU access, and aggregates results.

    Args:
        df: Input DataFrame with 'id' and 'user_prompt' columns.
        system_prompt: The system-level instruction string.
        model_name: HuggingFace model name or path.
        num_gpus: Number of GPUs / worker processes.
        engine_args: Additional kwargs for the LLM() constructor.
        sampling_params_dict: kwargs for SamplingParams().

    Returns:
        Aggregated list of dicts with 'id' and 'generated_text' keys.
    """
    logger = logging.getLogger("vllm_inference.data_parallel")

    # --- Partition data into chunks ---
    import numpy as np

    ids_list = df["id"].tolist()
    prompts_list = df["user_prompt"].tolist()

    ids_chunks = np.array_split(ids_list, num_gpus)
    prompts_chunks = np.array_split(prompts_list, num_gpus)

    logger.info(
        "Partitioned %d records into %d chunks (sizes: %s)",
        len(df),
        num_gpus,
        [len(c) for c in ids_chunks],
    )

    # --- Determine Real GPU IDs ---
    # Respect existing CUDA_VISIBLE_DEVICES if set by the user
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        real_gpus = [g.strip() for g in cvd.split(",")]
        if len(real_gpus) < num_gpus:
            raise ValueError(f"Requested {num_gpus} GPUs but only {len(real_gpus)} available in CUDA_VISIBLE_DEVICES.")
    else:
        real_gpus = [str(i) for i in range(num_gpus)]

    # --- Build worker arguments ---
    worker_args = [
        (
            real_gpus[gpu_id],
            gpu_id,
            ids_chunks[gpu_id].tolist(),
            prompts_chunks[gpu_id].tolist(),
            system_prompt,
            model_name,
            engine_args,
            sampling_params_dict,
        )
        for gpu_id in range(num_gpus)
    ]

    # --- Spawn workers ---
    # Use 'spawn' start method (required for CUDA — fork is unsafe with GPU contexts)
    ctx = multiprocessing.get_context("spawn")

    logger.info("Spawning %d data-parallel workers...", num_gpus)
    start_time = time.time()

    with ctx.Pool(processes=num_gpus) as pool:
        chunk_results = pool.map(_worker_fn, worker_args)

    elapsed = time.time() - start_time

    # --- Aggregate results ---
    all_results: List[Dict[str, Any]] = []
    for chunk in chunk_results:
        all_results.extend(chunk)

    logger.info(
        "All %d workers finished. Aggregated %d results in %.2fs.",
        num_gpus,
        len(all_results),
        elapsed,
    )

    return all_results


# ---------------------------------------------------------------------------
# Output Writing
# ---------------------------------------------------------------------------

def aggregate_and_write(
    results: List[Dict[str, Any]],
    output_dir: str,
    output_format: str,
    mode: str,
) -> str:
    """Write inference results to a single unified output file.

    Args:
        results: List of dicts with 'id' and 'generated_text' keys.
        output_dir: Directory to write the output file to.
        output_format: One of 'parquet', 'jsonl', or 'csv'.
        mode: The parallelism mode used ('data' or 'tensor'), included in filename.

    Returns:
        The path to the written output file.
    """
    logger = logging.getLogger("vllm_inference.output")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base_name = f"inference_results_{mode}_{timestamp}"

    df = pd.DataFrame(results)
    # Ensure deterministic ordering by original ID
    df = df.sort_values("id").reset_index(drop=True)

    if output_format == "parquet":
        file_path = out_path / f"{base_name}.parquet"
        df.to_parquet(file_path, index=False)
    elif output_format == "jsonl":
        file_path = out_path / f"{base_name}.jsonl"
        df.to_json(file_path, orient="records", lines=True, force_ascii=False)
    elif output_format == "csv":
        file_path = out_path / f"{base_name}.csv"
        df.to_csv(file_path, index=False)
    else:
        raise ValueError(f"Unsupported output format: {output_format}")

    logger.info(
        "Wrote %d results to %s (%s format)",
        len(df),
        file_path,
        output_format,
    )
    return str(file_path)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    """Main entry point: orchestrates the full inference pipeline.

    Pipeline stages:
      1. Parse CLI arguments
      2. Set up logging
      3. Load input data
      4. Load system prompt
      5. Load vLLM configuration
      6. Run inference (data-parallel or tensor-parallel)
      7. Write aggregated results
    """
    args = parse_args()
    logger = setup_logging(args.log_level)

    logger.info("=" * 70)
    logger.info("vLLM Offline Inference Framework")
    logger.info("=" * 70)
    logger.info("  Mode:        %s parallelism", args.mode)
    logger.info("  Model:       %s", args.model)
    logger.info("  Num GPUs:    %d", args.num_gpus)
    logger.info("  Input:       %s", args.input)
    logger.info("  Output dir:  %s", args.output_dir)
    logger.info("  Output fmt:  %s", args.output_format)
    logger.info("=" * 70)

    # --- Stage 1: Load data ---
    df = load_data(args.input)

    # --- Stage 2: Load system prompt ---
    system_prompt = load_system_prompt(args.system_prompt_path)

    # --- Stage 3: Load vLLM config ---
    engine_args, sampling_params_dict = load_vllm_config(args.vllm_config)

    # --- Stage 4: Run inference ---
    pipeline_start = time.time()

    if args.mode == "data":
        logger.info(">>> Running DATA PARALLELISM mode with %d GPUs", args.num_gpus)
        results = run_data_parallel(
            df=df,
            system_prompt=system_prompt,
            model_name=args.model,
            num_gpus=args.num_gpus,
            engine_args=engine_args,
            sampling_params_dict=sampling_params_dict,
        )
    elif args.mode == "tensor":
        logger.info(">>> Running TENSOR PARALLELISM mode with %d GPUs", args.num_gpus)
        # Format prompts in the main process (single tokenizer load)
        formatted_prompts = format_prompts(df, system_prompt, args.model)
        ids = df["id"].tolist()
        results = run_tensor_parallel(
            formatted_prompts=formatted_prompts,
            ids=ids,
            model_name=args.model,
            num_gpus=args.num_gpus,
            engine_args=engine_args,
            sampling_params_dict=sampling_params_dict,
        )
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    pipeline_elapsed = time.time() - pipeline_start

    # --- Stage 5: Write results ---
    output_file = aggregate_and_write(
        results=results,
        output_dir=args.output_dir,
        output_format=args.output_format,
        mode=args.mode,
    )

    logger.info("=" * 70)
    logger.info("Pipeline complete!")
    logger.info("  Total records processed: %d", len(results))
    logger.info("  Total pipeline time:     %.2fs", pipeline_elapsed)
    logger.info("  Output written to:       %s", output_file)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
