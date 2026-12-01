"""Checkpoint-bound text indexing and video retrieval."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from retrieval_kb import load_retrieval_kb, page_text
from wikivideoqa.files import sha256
from retrieval_profiles import load_catalog, resolve_profile

MODELS = {
    "2b": ("Qwen/Qwen3-VL-Embedding-2B", "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda", 2048),
    "8b": ("Qwen/Qwen3-VL-Embedding-8B", "2c4565515e0f265c6511776e7193b22c0968ddc7", 4096),
}
ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def swift_video_settings():
    os.environ.update(FORCE_QWENVL_VIDEO_READER="decord", FPS="2", FPS_MIN_FRAMES="2",
                      FPS_MAX_FRAMES="16", VIDEO_MAX_TOKEN_NUM="256")


def make_encoder(size, adapter, digest, snapshot=None):
    model, revision, dimension = MODELS[size]
    if sha256(Path(adapter) / "adapter_model.safetensors") != digest:
        raise ValueError("LoRA weights differ from the selected index")
    launch = dict(model=model, revision=revision, dimension=dimension,
                  adapter=str(adapter), adapter_sha256=digest)
    if size == "8b":
        from native_lora_encoder import NativeLoraEncoder
        return NativeLoraEncoder(launch)

    from huggingface_hub import snapshot_download
    swift_video_settings()
    sys.path[:0] = [str(ROOT / "training"), str(ROOT / "training/checkpoint_training/2b_swift")]
    from retrieval_encoder import RetrievalEncoder
    launch["base_model"] = str(snapshot or snapshot_download(model, revision=revision))
    return RetrievalEncoder(launch)


def encode_video(encoder, size, video):
    if size == "2b":
        return encoder.encode_rows([{"messages": [{"role": "user", "content": "<video>"}],
                                     "videos": [str(video)]}])
    import numpy as np
    from subprocess import run
    # Decode in the established subprocess so a broken stream cannot hang the model.
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with TemporaryDirectory(prefix="wikivideoqa-frames-") as directory:
        run([sys.executable, "-m", "wikivideoqa.decode_video", str(video), directory],
            check=True, timeout=180, env=env)
        path = Path(directory)
        return encoder.video(np.load(path / "frames.npy", allow_pickle=False),
                             read_json(path / "metadata.json"))


def check_vectors(vectors, count, dimension):
    import numpy as np
    if (vectors.shape != (count, dimension) or vectors.dtype != np.float32
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=.01)):
        raise ValueError("Expected finite, normalized float32 embeddings")


@contextmanager
def open_kb(path):
    kb = load_retrieval_kb(path)
    try:
        yield kb
    finally:
        if hasattr(kb, "close"):
            kb.close()


def article_records(kb):
    if hasattr(kb, "connection"):
        for qid, raw in kb.connection.execute("SELECT key, entry FROM pages ORDER BY key"):
            yield qid, json.loads(raw)
    else:
        yield from sorted(kb.items())


def build_index(catalog_path, profile_name, size, adapter, output, batch_size):
    import faiss
    import numpy as np
    if batch_size < 1 or output.exists():
        raise ValueError("Provide a positive batch size and a new output directory")
    catalog = load_catalog(catalog_path)
    profile = catalog["profiles"][profile_name]
    kb_path = Path(resolve_profile(profile_name, catalog_path, require_index=False)["WIKI_KB"]).absolute()
    kb_manifest_path = kb_path.parent / "manifest.json"
    kb_manifest = read_json(kb_manifest_path)
    if (kb_manifest.get("status") != "complete" or kb_manifest.get("key_type") != "qid"
            or sha256(kb_path) != kb_manifest["output_sha256"]):
        raise ValueError("Invalid published QID corpus")
    digest = sha256(adapter / "adapter_model.safetensors")
    model, revision, dimension = MODELS[size]
    encoder = make_encoder(size, adapter, digest)
    index = faiss.IndexHNSWFlat(dimension, 32)
    index.hnsw.efConstruction, index.hnsw.efSearch = 200, 64
    mapping = {}
    texts, qids, pending = [], [], []

    def encode_pending():
        block = encoder.texts(texts)
        check_vectors(block, len(texts), dimension)
        pending.append(block)
        texts.clear()

    def add_pending():
        index.add(np.concatenate(pending))
        for qid in qids:
            mapping[str(len(mapping))] = qid
        pending.clear()
        qids.clear()
        print(f"Indexed {index.ntotal:,} articles", file=sys.stderr, flush=True)

    with open_kb(kb_path) as kb:
        for qid, entry in article_records(kb):
            if not re.fullmatch(r"Q[1-9][0-9]*", qid) or entry.get("qid") != qid:
                raise ValueError(f"Invalid canonical article identity: {qid}")
            summary = entry["wikipedia_summary"]
            if not summary.strip():
                continue
            texts.append(entry["wikipedia_title"] + ":\\n" + summary)
            qids.append(qid)
            if len(texts) == batch_size or len(qids) == 8192:
                encode_pending()
            if len(qids) == 8192:
                add_pending()
        if texts:
            encode_pending()
        if pending:
            add_pending()

    if not mapping or index.ntotal != len(mapping):
        raise ValueError("Invalid index coverage")
    input_kb = dict(path=str(kb_path), sha256=kb_manifest["output_sha256"],
                    manifest_sha256=sha256(kb_manifest_path), count=kb_manifest["count"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wikivideoqa-index-", dir=output.parent) as directory:
        stage = Path(directory)
        faiss.write_index(index, str(stage / "kb_hnsw.index"))
        write_json(stage / "id_map.json", mapping)
        write_json(stage / "manifest.json", dict(status="complete", model=model, model_commit=revision,
            dimension=dimension, max_seq_length=8192, profile="title-summary", key_type="qid",
            metric="L2", normalized=True, M=32, efConstruction=200, efSearch=64,
            final_count=index.ntotal, inputs={"kb": input_kb}, kb_manifest_sha256=input_kb["manifest_sha256"],
            encoder=encoder.signature, index_sha256=sha256(stage / "kb_hnsw.index"),
            map_sha256=sha256(stage / "id_map.json")))
        name = f"kb_{profile['kb']}_qwen3vl{size.upper()}_local_lora"
        catalog["profiles"] = {name: dict(kb=profile["kb"], kb_path=str(kb_path),
            index_dir=str(output), embedder=f"qwen3vl{size.upper()}",
            model_revision=revision, max_seq_length=8192,
            adapter=str(adapter), adapter_sha256=digest)}
        write_json(stage / "retrieval_profiles.json", catalog)
        stage.rename(output)
    return {"catalog": str(output / "retrieval_profiles.json"), "profile": name, "vectors": index.ntotal}


def retrieve(catalog_path, name, video):
    import faiss
    profile = load_catalog(catalog_path)["profiles"][name]
    size = {"qwen3vl2B": "2b", "qwen3vl8B": "8b"}[profile["embedder"]]
    model, revision, dimension = MODELS[size]
    resolved = resolve_profile(name, catalog_path)
    index_path = Path(resolved["INDEX_PATH"])
    mapping_path = Path(resolved["INDEX_PATH_JSON"])
    manifest = read_json(index_path.parent / "manifest.json")
    digest = profile.get("adapter_sha256")
    if (not digest or manifest["encoder"]["adapter_sha256"] != digest
            or (manifest["model"], manifest["model_commit"], manifest["dimension"]) != (model, revision, dimension)):
        raise ValueError("Select a fine-tuned index coupled to its retriever and adapter")
    if sha256(index_path) != manifest["index_sha256"] or sha256(mapping_path) != manifest["map_sha256"]:
        raise ValueError("The index or QID map differs from its manifest")
    index = faiss.read_index(str(index_path))
    mapping = read_json(mapping_path)
    if (index.d != dimension or index.ntotal < 3 or index.ntotal != manifest["final_count"]
            or index.ntotal != len(mapping) or index.metric_type != faiss.METRIC_L2
            or index.hnsw.nb_neighbors(1) != 32 or index.hnsw.efConstruction != 200):
        raise ValueError("Invalid HNSW index or QID map")
    index.hnsw.efSearch = 64
    encoder = make_encoder(size, Path(profile["adapter"]), digest)
    if encoder.signature != manifest["encoder"]:
        raise ValueError("The query encoder differs from the index encoder")
    vector = encode_video(encoder, size, video)
    check_vectors(vector, 1, dimension)
    scores, ids = index.search(vector, 3)
    if (ids < 0).any():
        raise ValueError("Incomplete top-three ranking")
    documents = []
    with open_kb(resolved["WIKI_KB"]) as kb:
        for rank, (score, identifier) in enumerate(zip(scores[0], ids[0]), 1):
            qid = mapping[str(int(identifier))]
            article = kb[qid]
            text = page_text(article)
            if not text.strip():
                raise ValueError(f"Empty Wikipedia article: {qid}")
            documents.append(dict(rank=rank, qid=qid, distance=float(score), text=text,
                                  title=article["wikipedia_title"]))
    return {"profile": name, "video": str(video), "documents": documents}
