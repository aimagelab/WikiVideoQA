"""Command-line entry point for the WikiVideoQA train-to-answer pipeline."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "backends/generation/scripts")]

from wikivideoqa.retrieval import build_index, read_json, retrieve
from wikivideoqa.training import prepare_training, train


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare-training", help="Map the released training positives to local videos")
    prepare.add_argument("--config", type=Path, required=True)
    prepare.add_argument("--size", choices=("2b", "8b"), required=True)
    prepare.add_argument("--base-model", type=Path, help="Local snapshot of the pinned base model")
    prepare.add_argument("--output", type=Path, required=True)
    training = commands.add_parser("train", help="Run the prepared Swift recipe under torchrun")
    training.add_argument("--run", type=Path, required=True)

    index = commands.add_parser("build-index", help="Encode Wikipedia and build a FAISS HNSW index")
    index.add_argument("--config", type=Path, required=True)
    index.add_argument("--size", choices=("2b", "8b"), required=True)
    index.add_argument("--adapter", type=Path, required=True)
    index.add_argument("--output", type=Path, required=True)
    index.add_argument("--batch-size", type=int, default=8)

    for name, description in (
        ("retrieve", "Retrieve the top three documents from a video"),
        ("generate", "Generate an answer from a video, question and retrieved documents"),
        ("infer", "Retrieve documents and generate an answer in one command"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--video", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name != "retrieve":
            command.add_argument("--question", required=True)
            command.add_argument("--media-cache", type=Path)
        if name == "generate":
            command.add_argument("--retrieved", type=Path, required=True)
    return parser.parse_args()


def local_path(config, key, config_file):
    value = config.get(key)
    if not value:
        return None
    path = Path(value).expanduser()
    return (config_file.parent / path).absolute()


def save_result(output, result):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".wikivideoqa-result-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        output.hardlink_to(staged)


def main():
    args = parse_args()
    if args.command == "train":
        train(args.run.resolve(strict=True))
        return
    config_file = args.config.resolve(strict=True)
    config = read_json(config_file)
    output = args.output.absolute()
    if output.exists():
        raise FileExistsError(output)
    if args.command == "prepare-training":
        source = local_path(config, "training_positives", config_file)
        videos = local_path(config, "videos", config_file)
        result = prepare_training(args.size, source.resolve(strict=True), videos.resolve(strict=True),
                                  args.base_model.resolve(strict=True) if args.base_model else None, output)
    elif args.command == "build-index":
        catalog = local_path(config, "catalog", config_file)
        result = build_index(catalog, config["profile"], args.size, args.adapter.resolve(strict=True),
                             output, args.batch_size)
    else:
        video = args.video.resolve(strict=True)
        if args.command == "retrieve":
            result = retrieve(local_path(config, "catalog", config_file), config["profile"], video)
        elif args.command == "generate":
            from wikivideoqa.generation import generate
            cache = (args.media_cache or output.parent / ".media").absolute()
            result = generate(video, args.question, read_json(args.retrieved), cache,
                              local_path(config, "generator_weights", config_file),
                              local_path(config, "formatter_python", config_file))
        else:
            generator_python = local_path(config, "generation_python", config_file) or sys.executable
            with TemporaryDirectory(prefix="wikivideoqa-infer-") as temp:
                documents = Path(temp) / "retrieved.json"
                # The retrieval subprocess exits before vLLM allocates the GPU.
                subprocess.run([sys.executable, "-m", "wikivideoqa", "retrieve",
                                "--config", config_file, "--video", video, "--output", documents], check=True)
                print("Retrieved three Wikipedia articles. Starting answer generation.", file=sys.stderr, flush=True)
                generation = [generator_python, "-m", "wikivideoqa", "generate",
                              "--config", config_file, "--video", video, "--question", args.question,
                              "--retrieved", documents, "--output", output]
                if args.media_cache:
                    generation += ["--media-cache", args.media_cache]
                subprocess.run(generation, check=True)
            return
        save_result(output, result)
        return
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
