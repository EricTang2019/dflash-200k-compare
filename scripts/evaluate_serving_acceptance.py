#!/usr/bin/env python3
"""Run a small serving benchmark and log DFlash acceptance metrics.

The script assumes a vLLM OpenAI-compatible server is already running. It sends a
fixed prompt set, parses vLLM's ``SpecDecoding metrics`` lines from the server
log, and writes a JSON summary. If requested, the same metrics are logged to
Weights & Biases.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_PROMPTS = [
    "Explain speculative decoding clearly, including why acceptance rate matters.",
    "Write a concise Python function to topologically sort a directed acyclic graph.",
    "Compare beam search, greedy decoding, and nucleus sampling for LLM inference.",
    "Give a rigorous but intuitive explanation of KL divergence.",
    "Summarize the main tradeoffs of serving LLMs with tensor parallelism.",
    "Design a small experiment to compare two draft model training losses.",
    "Translate this sentence to Chinese and explain two possible nuances: The model is fast but brittle.",
    "Solve step by step: if a batch has 4096 tokens and each request averages 512 tokens, how many requests fit?",
    "Write a short review of a paper proposing DFlash-style speculative decoding.",
    "Explain why padding tokens can break anchor selection in a compiled attention mask.",
    "Give pseudocode for measuring tokens per second from an OpenAI-compatible API.",
    "What are common causes of low speculative decoding acceptance rate?",
    "Draft a polite email asking a cluster admin about repeated node failures.",
    "Explain the difference between assistant-token masking and full-sequence language modeling.",
    "Create a checklist for validating an LLM training data preprocessing pipeline.",
    "Write a compact bash script pattern for launching and cleaning up a background server.",
    "Explain how Qwen3 thinking mode can affect response regeneration datasets.",
    "Compare training on original ShareGPT responses versus regenerated rollout responses.",
    "Give an example of a benchmark result table for dense versus speculative decoding.",
    "Explain why max_model_len must be larger than prompt_tokens + max_tokens.",
]


def load_prompts(path: str | None, limit: int) -> list[str]:
    if path is None:
        prompts = DEFAULT_PROMPTS
    else:
        prompts = []
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                if len(prompts) >= limit:
                    break
                if not line.strip():
                    continue
                obj = json.loads(line)
                prompt = (
                    obj.get("prompt")
                    or obj.get("question")
                    or obj.get("text")
                    or obj.get("instruction")
                )
                if prompt is None and isinstance(obj.get("messages"), list):
                    prompt = "\n".join(
                        str(msg.get("content", ""))
                        for msg in obj["messages"]
                        if isinstance(msg, dict)
                    ).strip()
                if prompt:
                    prompts.append(prompt)

    if not prompts:
        raise ValueError("No prompts available for serving eval")

    repeats = (limit + len(prompts) - 1) // len(prompts)
    return (prompts * repeats)[:limit]


def get_model_id(port: int) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=60) as response:
        payload = json.loads(response.read())
    return payload["data"][0]["id"]


def request_one(
    port: int,
    model: str,
    idx: int,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout: int,
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read())
    latency = time.perf_counter() - start
    usage = data.get("usage") or {}
    choice = data["choices"][0]
    message = choice.get("message") or {}
    return {
        "idx": idx,
        "ok": True,
        "latency_s": latency,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "finish_reason": choice.get("finish_reason"),
        "text_head": str(message.get("content", ""))[:200],
    }


def parse_spec_decoding_metrics(log_path: str | None) -> dict[str, Any]:
    if log_path is None:
        return {}

    text = Path(log_path).read_text(encoding="utf-8", errors="ignore")
    sections = text.split("SpecDecoding metrics:")
    if len(sections) <= 1:
        return {"acceptance_parse_error": "No SpecDecoding metrics found"}

    drafted_tokens: list[int] = []
    acceptances: list[list[float]] = []
    for section in sections[1:]:
        first_line = section.split("\n", 1)[0]
        try:
            drafted = int(first_line.split("Drafted: ", 1)[1].split()[0])
            acceptance_str = first_line.split("Per-position acceptance rate: ", 1)[1]
            acceptance_str = acceptance_str.split(", Avg", 1)[0]
            values = [float(item.strip()) for item in acceptance_str.split(",")]
        except (IndexError, ValueError):
            continue
        drafted_tokens.append(drafted)
        acceptances.append(values)

    if not drafted_tokens:
        return {"acceptance_parse_error": "SpecDecoding metrics were present but unparsable"}

    max_len = max(len(row) for row in acceptances)
    totals = [0.0] * max_len
    total_drafted = float(sum(drafted_tokens))
    for drafted, row in zip(drafted_tokens, acceptances, strict=True):
        for pos, value in enumerate(row):
            totals[pos] += drafted * value

    weighted = [value / total_drafted for value in totals]
    conditional = []
    previous = 1.0
    for value in weighted:
        conditional.append(value / previous if previous else None)
        previous = value

    # vLLM's per-position rates are prefix acceptance probabilities for drafted
    # positions. Add one for the verifier-produced anchor token to match the
    # "average serving accepted length" convention used in the 50K notes.
    accepted_len = 1.0 + sum(weighted)

    return {
        "serving/accepted_len": accepted_len,
        "serving/total_drafted_tokens": int(sum(drafted_tokens)),
        "serving/num_specdec_metric_samples": len(drafted_tokens),
        **{f"serving/accept_pos_{idx + 1}": value for idx, value in enumerate(weighted)},
        **{
            f"serving/conditional_accept_pos_{idx + 1}": value
            for idx, value in enumerate(conditional)
            if value is not None
        },
    }


def maybe_log_wandb(args: argparse.Namespace, metrics: dict[str, Any]) -> None:
    if not args.wandb_project:
        return

    try:
        import wandb  # type: ignore[import-not-found]
    except ImportError:
        print("wandb is not installed; skipping wandb logging", flush=True)
        return

    init_kwargs: dict[str, Any] = {
        "project": args.wandb_project,
        "name": args.wandb_run_name or args.tag,
        "group": args.wandb_group,
        "dir": str(args.out_dir),
        "resume": "allow",
    }
    if args.wandb_entity:
        init_kwargs["entity"] = args.wandb_entity
    if args.wandb_run_id:
        init_kwargs["id"] = args.wandb_run_id

    run = wandb.init(**init_kwargs)
    run.log(metrics, step=args.epoch)
    run.finish()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--server-log")
    parser.add_argument("--prompts-jsonl")
    parser.add_argument("--num-prompts", type=int, default=80)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--request-timeout", type=int, default=900)
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group")
    parser.add_argument("--wandb-run-id")
    parser.add_argument("--wandb-run-name")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(args.prompts_jsonl, args.num_prompts)
    model = get_model_id(args.port)

    rows: list[dict[str, Any]] = []
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [
            executor.submit(
                request_one,
                args.port,
                model,
                idx,
                prompt,
                args.max_tokens,
                args.temperature,
                args.top_p,
                args.request_timeout,
            )
            for idx, prompt in enumerate(prompts)
        ]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    elapsed = time.perf_counter() - start

    rows.sort(key=lambda row: row["idx"])
    result_path = args.out_dir / f"{args.tag}_requests.jsonl"
    with result_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    latencies = [row["latency_s"] for row in rows]
    completion_tokens = [row["completion_tokens"] for row in rows]
    finish_counts: dict[str, int] = {}
    for row in rows:
        reason = str(row.get("finish_reason"))
        finish_counts[reason] = finish_counts.get(reason, 0) + 1

    metrics: dict[str, Any] = {
        "epoch": args.epoch,
        "arm": args.arm,
        "serving/num_prompts": len(rows),
        "serving/elapsed_s": elapsed,
        "serving/latency_mean_s": statistics.mean(latencies),
        "serving/latency_median_s": statistics.median(latencies),
        "serving/completion_tokens": sum(completion_tokens),
        "serving/completion_tok_s": sum(completion_tokens) / elapsed if elapsed else 0.0,
        "serving/finish_stop": finish_counts.get("stop", 0),
        "serving/finish_length": finish_counts.get("length", 0),
    }
    metrics.update(parse_spec_decoding_metrics(args.server_log))

    summary_path = args.out_dir / f"{args.tag}_summary.json"
    summary_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print("SUMMARY " + json.dumps(metrics, sort_keys=True), flush=True)

    maybe_log_wandb(args, metrics)


if __name__ == "__main__":
    main()
