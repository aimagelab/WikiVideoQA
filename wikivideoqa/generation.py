"""Video and article generation with the released Qwen3.5-9B protocol."""

import json
import os
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def context_input(documents, question, articles):
    from retrieval_context_policy import text_sha
    qids = [item["qid"] for item in documents]
    if len(qids) != 3 or len(set(qids)) != 3:
        raise ValueError("Pass three distinct documents in retrieval order")
    if len(articles) != 3 or any(not article.strip() for article in articles):
        raise ValueError("An article has no generation context")
    context = "\n\n".join(articles)
    spans = []
    offset = 0
    for text in articles:
        spans.append([offset, offset + len(text)])
        offset += len(text) + 2
    prompt = (
        "\nGiven the context retrieved, answer the question based on the video above.\n"
        f"Question: {question}\n\n\nContext:\n\n{context}\n\n\n"
        "If the context does not help with the question, try to shortly answer it anyway.\n"
        "Give a short answer: "
    )
    return dict(top_k=3, articles=[{"qid": qid} for qid in qids], retrieved_qids=qids,
                question=question, status="ok", errors=[], context=context,
                context_sha256=text_sha(context), article_spans=spans, prompt=prompt)


def format_documents(documents, interpreter):
    if interpreter:
        program = (
            "import json,sys; from article_formatting import page_chunks; "
            "print(json.dumps([page_chunks(text) for text in json.load(sys.stdin)]))"
        )
        result = subprocess.run([interpreter, "-c", program],
            input=json.dumps([doc["text"] for doc in documents]), text=True, check=True,
            capture_output=True, env=dict(os.environ, PYTHONPATH=str(ROOT / "src")))
        return ["\n\n".join(chunks) for chunks in json.loads(result.stdout)]
    from article_formatting import page_chunks
    return ["\n\n".join(page_chunks(doc["text"])) for doc in documents]


def generate(video, question, retrieved, cache, weights=None, formatter_python=None):
    print("Loading the Qwen3.5-9B generation runtime", file=sys.stderr, flush=True)
    import numpy as np
    from PIL import Image
    from huggingface_hub import snapshot_download
    import inference_backend as runner
    from retrieval_context_policy import fit_context, render_retrieval_prompt
    from retrieval_multimodal_budget import MultimodalCounter

    if Path(retrieved["video"]).resolve(strict=True) != video:
        raise ValueError("The retrieved documents belong to a different video")
    catalog, model = runner.load_model(runner.DEFAULT_CATALOG, "qwen35-9b")
    snapshot = weights or Path(snapshot_download(model["hf_id"], revision=model["revision"]))
    template_dir = runner.DEFAULT_CATALOG.parent
    template = (template_dir / model["template_path"]).read_text()
    # Both model and token-count preflight use the same local snapshot.
    model = dict(model, hf_id=str(snapshot), max_model_len=262144)
    config = dict(model=model, generation=catalog["generation"], runtime=catalog["runtime"])
    policy = catalog["media"]
    video_hash = runner.file_hash(video)
    cache.mkdir(parents=True, exist_ok=True)
    record = {"path": str(video), "sha256": video_hash, "media_key": video_hash}
    dest = runner.prepare_video(record, cache, policy)
    manifest = runner.read_json(dest / "manifest.json")
    frames = np.stack([np.array(Image.open(dest / f"frame_{i:02d}.png").convert("RGB"))
                       for i in range(policy["num_frames"])])
    print("Counting the video and article tokens", file=sys.stderr, flush=True)
    counter = MultimodalCounter(config, runner, str(snapshot))
    counter.bind_media(frames, manifest)
    print("Formatting the three Wikipedia articles", file=sys.stderr, flush=True)
    formatted = format_documents(retrieved["documents"], formatter_python)
    document_input = context_input(retrieved["documents"], question, formatted)

    def render(text):
        return render_retrieval_prompt(runner, text, question, model, template, config["generation"])

    fitted, audit = fit_context(document_input, counter.tokenizer, render,
                               model["max_model_len"] - model["max_new_tokens"], count_rendered=counter)
    prompt = render(fitted)
    expected = counter(prompt)
    del counter, frames
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    print("Loading Qwen3.5-9B for generation", file=sys.stderr, flush=True)
    backend = runner.LocalBackend(config)
    raw = backend.generate({"prompt": prompt}, dest, manifest)
    if raw["usage"]["input_tokens"] != expected:
        raise ValueError("Generation input length differs from the fitted multimodal prompt")
    answer, status = runner.answer_text(raw["text"], raw["finish_reason"])
    return {**retrieved, "question": question, "answer": answer, "generation_status": status,
            "generator": "Qwen/Qwen3.5-9B", "generator_revision": model["revision"],
            "context_limit": audit, "usage": raw["usage"]}
