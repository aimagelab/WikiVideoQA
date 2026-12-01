"""Judge answer predictions against their ground truths with the paper protocol."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import mllm_judge_nothinking4096 as policy
from .original_judge import create_judge_messages

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ENGINE = dict(dtype="bfloat16", tensor_parallel_size=1, gpu_memory_utilization=0.90,
              max_model_len=16384, max_num_seqs=8, max_num_batched_tokens=4096,
              enforce_eager=True, language_model_only=True, enable_prefix_caching=False, seed=0)
SAMPLING = dict(temperature=0.0, max_tokens=4096, seed=0, top_p=1.0, top_k=-1)
BATCH_SIZE = 64
PACKAGES = {"vllm": "0.22.0+cu129", "torch": "2.11.0+cu129",
            "transformers": "5.12.1", "tokenizers": "0.22.2"}


def read_rows(args):
    if args.answer:
        answer = json.loads(args.answer.read_text())
        rows = [dict(sample_id=answer.get("sample_id", args.answer.stem),
                     question=answer["question"], reference=args.reference,
                     prediction=answer["answer"])]
    else:
        rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    seen = set()
    for row in rows:
        sample_id = row["sample_id"]
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError(f"Expected a unique nonempty sample_id: {sample_id!r}")
        seen.add(sample_id)
        for key in ("question", "reference"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"{sample_id}: expected a nonempty {key}")
        if row["prediction"] is not None and not isinstance(row["prediction"], str):
            raise ValueError(f"{sample_id}: expected a string or null prediction")
    if not rows:
        raise ValueError("No inputs to judge")
    return rows


def judge_rows(rows, weights):
    os.environ.update(VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                      VLLM_WORKER_MULTIPROC_METHOD="spawn", TVM_FFI_DISABLE_TORCH_C_DLPACK="1",
                      OMP_NUM_THREADS="8", TOKENIZERS_PARALLELISM="false")
    results = {
        row["sample_id"]: dict(correct=False, judge_parse_valid=None,
                               decision_source="no_answer_policy", judge_raw_output=None)
        for row in rows if row["prediction"] is None
    }
    pending = [row for row in rows if row["prediction"] is not None]
    if pending:
        for name, expected in PACKAGES.items():
            actual = importlib.metadata.version(name)
            if actual != expected:
                raise ValueError(f"Judge requires {name}=={expected}, found {actual}")
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        snapshot = str(weights or snapshot_download(MODEL, revision=REVISION))
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        prompts = []
        for row in pending:
            messages = policy.messages(create_judge_messages, row["question"], row["reference"],
                                       row["prediction"])
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
            if len(tokenizer.encode(prompt, add_special_tokens=False)) + SAMPLING["max_tokens"] > ENGINE["max_model_len"]:
                raise ValueError(f"Judge context overflow for {row['sample_id']}")
            prompts.append(prompt)

        engine = LLM(model=snapshot, tokenizer=snapshot, **ENGINE)
        for start in range(0, len(pending), BATCH_SIZE):
            batch = prompts[start:start + BATCH_SIZE]
            outputs = engine.generate(batch, SamplingParams(**SAMPLING), use_tqdm=False)
            if len(outputs) != len(batch):
                raise ValueError("Judge omitted outputs")
            for row, prompt, output in zip(pending[start:start + BATCH_SIZE], batch, outputs):
                if output.prompt != prompt:
                    raise ValueError("vLLM output order mismatch")
                raw = output.outputs[0]
                results[row["sample_id"]] = dict(**policy.parse(raw.text, raw.finish_reason),
                                                judge_raw_output=raw.text, finish_reason=raw.finish_reason,
                                                token_ids=list(raw.token_ids), stop_reason=raw.stop_reason)
    return [{**row, **results[row["sample_id"]], "judge_model": MODEL,
             "judge_revision": REVISION, "judge_protocol": policy.PROTOCOL} for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="JSONL with sample_id, question, reference and prediction")
    source.add_argument("--answer", type=Path, help="Answer JSON produced by wikivideoqa infer")
    parser.add_argument("--reference", help="Ground truth for --answer")
    parser.add_argument("--weights", type=Path, help="Local snapshot of the pinned judge model")
    parser.add_argument("--output", type=Path, required=True, help="New judgments JSONL")
    args = parser.parse_args()
    if (args.answer is None) != (args.reference is None):
        parser.error("--answer and --reference must be used together")
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = read_rows(args)
    weights = args.weights.resolve(strict=True) if args.weights else None
    results = judge_rows(rows, weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wikivideoqa-judge-", dir=args.output.parent) as temp:
        staged = Path(temp) / args.output.name
        with staged.open("w", encoding="utf-8") as handle:
            for row in results:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        args.output.hardlink_to(staged)


if __name__ == "__main__":
    main()
