"""Bind the released contrasts to local videos and launch the Swift training."""

import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from wikivideoqa.files import sha256
from wikivideoqa.retrieval import MODELS, ROOT, read_json, swift_video_settings, write_json


def prepare_training(size, source, videos, snapshot, output):
    model, revision, _ = MODELS[size]
    if snapshot is None:
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(model, revision=revision))
    if output.exists():
        raise FileExistsError(output)
    release = read_json(source / "manifest.json")
    if release["schema"] != "wikivideoqa-training-positives-v1":
        raise ValueError("Unexpected training input schema")
    config = read_json(ROOT / "configs" / f"retriever-{size}.json")
    config["model"] = str(snapshot)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wikivideoqa-training-", dir=output.parent) as directory:
        stage = Path(directory)
        ids = set()
        for split, expected_count in (("train", 10032), ("val", 1540)):
            name = split + ".jsonl"
            path = source / name
            if sha256(path) != release["files"][name]["sha256"]:
                raise ValueError(f"Training inputs changed: {name}")
            count = 0
            with path.open() as infile, (stage / name).open("w") as outfile:
                for line in infile:
                    row = json.loads(line)
                    meta = row["chat_template_kwargs"]["kbvqa"]
                    vid = meta["video_id"]
                    if not re.fullmatch(r"[0-9a-f]{64}", vid) or vid in ids or meta["split"] != split:
                        raise ValueError(f"Invalid training video identity: {vid}")
                    path = videos / f"{vid}.mp4"
                    if not path.is_file() or not path.stat().st_size:
                        raise FileNotFoundError(path)
                    row["videos"] = [str(path)]
                    meta["video_path"] = path.name
                    outfile.write(json.dumps(row, ensure_ascii=False) + "\n")
                    ids.add(vid)
                    count += 1
            if count != expected_count:
                raise ValueError(f"Unexpected {split} video count: {count}")
        write_json(stage / "base_config.json", config)
        write_json(stage / "manifest.json", dict(size=size, model=model, revision=revision,
            global_batch=128, expected_adapter_tensors={"2b": 392, "8b": 504}[size],
            expected_steps=79 * config["num_train_epochs"],
            input_sha256={name: sha256(stage / name) for name in ("train.jsonl", "val.jsonl", "base_config.json")}))
        stage.rename(output)
    return {"run": str(output), "model": model, "epochs": config["num_train_epochs"]}


def train(run):
    manifest = read_json(run / "manifest.json")
    for name, expected in manifest["input_sha256"].items():
        if sha256(run / name) != expected:
            raise ValueError(f"Prepared training input changed: {name}")
    if int(os.environ.get("WORLD_SIZE", "1")) != 16:
        raise ValueError("Paper training uses torchrun with 16 ranks and batch size 8 per rank")
    swift_video_settings()
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if manifest["size"] == "8b":
        os.environ["KBVQA_MLP_CHUNK_TOKENS"] = "2048"
    else:
        os.environ.pop("KBVQA_MLP_CHUNK_TOKENS", None)
    # torchrun already launched one process per rank.
    engine = ROOT / "training/checkpoint_training" / (manifest["size"] + "_swift")
    command = [sys.executable, str(engine / "run_distributed_training.py"),
               "--root", str(run), "--stage", "train", "--batch", "8", "--full"]
    if manifest["size"] == "8b":
        command.append("--first-epoch-checkpoint-only")
    os.execv(sys.executable, command)
