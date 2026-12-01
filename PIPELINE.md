# WikiVideoQA pipeline

[Read the paper on arXiv](https://arxiv.org/abs/2612.04507).

Run these commands from the repository root. User-specific paths belong in
`configs/local.json`, copied from [configs/local.example.json](configs/local.example.json).
Paths in this file can be absolute or relative to the configuration file.

## Set up the data and environments

### 8B retriever and Qwen3.5-9B generator

The example uses Linux x86-64 and an NVIDIA GPU. Use Python 3.10 for the 8B
retriever (the FAISS 1.7.2 wheels stop at CPython 3.10) and Python 3.11 for
the generation lock. Install the matching Python 3.11 development headers
and a C compiler for Triton. The locked generation stack uses PyTorch built
for CUDA 13.0 and requires a compatible NVIDIA driver.

With `uv`, create the three environments in a directory of your choice.
On systems where GPU nodes are offline, install packages and download weights
on a host with internet access and use storage the GPU nodes can read.

```bash
export RUN_DIR=/absolute/path/to/wikivideoqa-run
mkdir -p "$RUN_DIR"
uv venv --python 3.10 "$RUN_DIR/retrieval"
uv venv --python 3.11 "$RUN_DIR/generation"
uv venv --python 3.11 "$RUN_DIR/formatter"

uv pip install --python "$RUN_DIR/retrieval/bin/python" \
  --index-url https://download.pytorch.org/whl/cu126 \
  torch==2.6.0+cu126 torchvision==0.21.0+cu126
uv pip install --python "$RUN_DIR/retrieval/bin/python" \
  transformers==4.57.1 sentence-transformers==5.6.0 accelerate==1.12.0 \
  numpy==1.26.4 faiss-cpu==1.7.2 decord==0.6.0 huggingface-hub==0.36.2 \
  einops ninja packaging setuptools wheel

uv pip install --python "$RUN_DIR/generation/bin/python" --require-hashes \
  -r backends/generation/requirements-mllm-vllm-lock.txt
uv pip check --python "$RUN_DIR/generation/bin/python"
uv pip install --python "$RUN_DIR/formatter/bin/python" 'spacy==3.7.5' 'click<9'
```

Install [FlashAttention 2.8.3](https://github.com/Dao-AILab/flash-attention/tree/v2.8.3)
in the retrieval environment. The upstream wheel must match CPython 3.10,
PyTorch 2.6 with CUDA 12 and `cxx11abiTRUE`, and the host's glibc.
To build from source, make the CUDA 12.6 toolkit (`nvcc`) and a compatible
C++ compiler available in your environment, then run:

```bash
FLASH_ATTENTION_FORCE_BUILD=TRUE uv pip install \
  --python "$RUN_DIR/retrieval/bin/python" --no-build-isolation flash-attn==2.8.3
```

### Download weights and configure retrieval

Use the same Hugging Face cache on the download and GPU hosts. The bundle
setup downloads and verifies the matching pinned LoRA adapter automatically.

```bash
export HF_HOME="$RUN_DIR/hf-cache"
export HF_HUB_CACHE="$HF_HOME/hub"
HF="$RUN_DIR/retrieval/bin/hf"

"$HF" download Qwen/Qwen3-VL-Embedding-8B \
  --revision 2c4565515e0f265c6511776e7193b22c0968ddc7
GENERATOR_WEIGHTS=$("$HF" download Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a)
```

Download the retrieval bundle from the WikiVideoQA dataset repository. If
you already have the ZIP, set `BUNDLE_ZIP` to its local path. For one smoke
test you can extract just the 200k corpus and the trained 8B index:

```bash
BUNDLE_NAME=kb_videoqa_retrieval_v1_20261127_r5
BUNDLE_ZIP=$("$HF" download aimagelab/WikiVideoQA "$BUNDLE_NAME.zip" --repo-type dataset)
BUNDLE="$RUN_DIR/$BUNDLE_NAME"
PROFILE=kb_200k_qwen3vl8B_lora_lr1e-5_epoch1_native
unzip "$BUNDLE_ZIP" \
  "$BUNDLE_NAME/configure_retrieval.py" "$BUNDLE_NAME/retrieval_profiles.json" \
  "$BUNDLE_NAME/knowledge_bases/200k/*" "$BUNDLE_NAME/indexes/$PROFILE/*" \
  -d "$RUN_DIR"

"$RUN_DIR/retrieval/bin/python" "$BUNDLE/configure_retrieval.py" \
  "$RUN_DIR/runtime" --profile "$PROFILE"
```

Use a new directory for the runtime catalog. In `configs/local.json`, set
`catalog` to `$RUN_DIR/runtime/retrieval_profiles.json`, `profile` to
`$PROFILE`, `generation_python` to `$RUN_DIR/generation/bin/python`,
`formatter_python` to `$RUN_DIR/formatter/bin/python`, and
`generator_weights` to the snapshot path printed by the generator download
(`$GENERATOR_WEIGHTS`). Paste the expanded paths into the JSON. If omitted,
`generator_weights` defaults to the pinned snapshot in the Hugging Face cache.

For large corpora, the loader uses the SQLite cache provided with the bundle.
To build a missing cache yourself, install `ijson` in the retrieval environment
and run `python src/retrieval_kb.py --build /path/to/corpus.json`. Set
`KBVQA_KB_CACHE` to choose a writable cache directory. It defaults to
`${XDG_CACHE_HOME:-$HOME/.cache}/wikivideoqa/kb`.

For the larger corpus use the corresponding `kb_2M_` profile with its
corpus and index. For the trained 2B retriever use
`kb_200k_qwen3vl2B_lora_epoch1_swift`. Swift training and 2B retrieval
require the training revision of
[ms-swift](https://github.com/modelscope/ms-swift/tree/fbc61cf2b714ade30ed29f28ddd63be61f6ebb50),
PyTorch 2.7.1 with CUDA 11.8, Transformers 5.2.0, PEFT 0.20.0, Accelerate
1.12.0, Decord 0.6.0 and Qwen VL Utils 0.0.14. The CLI loads the bundled
training template, loss and video loader. Install FAISS in this environment
when building or querying a 2B index.

## Try a test question

In the [WikiVideoQA test split](https://huggingface.co/datasets/aimagelab/WikiVideoQA),
find sample `Q118931:000:qa01`. To download the test Parquet file used by
the smoke test:

```bash
"$HF" download aimagelab/WikiVideoQA data/test.parquet --repo-type dataset \
  --revision 62e8b2458946f5201da4cd6c615a1bfeb40d0213
```

Download the row's `video_url`. The smoke test used the original WebM
bytes. For inference on a single clip you can pass the local file directly.
For training use `<split_video_id>.mp4`. Downloads can be
WebM, Ogg, GIF or a still image. Check the media type before preparing clips.
If Decord cannot read a video container but FFmpeg can decode it, transcode
to MP4 and check that both retrieval and generation can read the result.
For example, for an Ogg source:

```bash
ffmpeg -i source.ogv -map 0:v:0 -an \
  -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -c:v libx264 -pix_fmt yuv420p \
  '/path/to/videos/<split_video_id>.mp4'
```

Replace `<split_video_id>` with the row's ID.

Run inference with the downloaded Apophis clip:

```bash
"$RUN_DIR/retrieval/bin/python" -m wikivideoqa infer \
  --config configs/local.json --video /path/to/Apophis_February_2021_NBO.webm \
  --question "What is the approximate diameter of this celestial object?" \
  --output "$RUN_DIR/results/answer.json"
```

The clean-clone run returned QIDs `Q118931`, `Q709582` and `Q1048303`
in that order, with `generation_status: ok` and the answer “The approximate
diameter of Asteroid (99942) Apophis is 370 meters.”

## Train a retriever

Set `training_positives` in `configs/local.json` to the
`wikivideoqa-training-inputs/` folder inside the extracted bundle. Set
`videos` to the directory containing the training and validation clips named
`<split_video_id>.mp4`.

Run the [8B training script](training/checkpoint_training/8b_swift/run_distributed_training.py)
through the CLI:

```bash
python -m wikivideoqa prepare-training \
  --config configs/local.json --size 8b --output runs/train-8b
torchrun --nnodes=1 --nproc-per-node=16 --module wikivideoqa train --run runs/train-8b
```

For the [2B training script](training/checkpoint_training/2b_swift/run_distributed_training.py),
use `--size 2b` and `runs/train-2b` in the same commands. For multiple hosts,
use 16 total ranks with the corresponding `torchrun` rendezvous arguments
and the same prepared run path on each host. Pass
`--base-model /path/to/base-snapshot` to `prepare-training` to use local weights.

## Build an index

Select the target knowledge base via `catalog` and `profile`. To build with
your own checkpoint, the stock `kb_200k_qwen3vl8B` or `kb_2M_qwen3vl8B`
profile suffices to configure the corpus. Pass the trained checkpoint or
a downloaded adapter:

```bash
python -m wikivideoqa build-index \
  --config configs/local.json --size 8b \
  --adapter runs/train-8b/train/output/checkpoint-79 \
  --output runs/index-8b-200k
```

This computes normalized title-and-summary vectors, adds them to an L2
HNSW index and saves `kb_hnsw.index`, `id_map.json`, a manifest and a new
`retrieval_profiles.json`. It streams text batches and keeps the FAISS
graph in RAM. The 2M build requires substantially more RAM and disk space
than the 200k build. A newly constructed HNSW graph can differ at the
nearest-neighbor boundary because graph construction is parallel. Use the
precomputed index for comparisons against the original rankings.

To use the new index, point `catalog` to its generated catalog and use the
`profile` printed by the command.

## Retrieve and generate

```bash
python -m wikivideoqa infer --config configs/local.json \
  --video /path/to/clip.mp4 --question "Where was the building constructed?" \
  --output results/answer.json
```

The retriever encodes the video, searches FAISS and resolves the top three
QIDs to full Wikipedia articles. The generator receives the same video,
the question and those articles in retrieval order. The prompt is fitted to
the multimodal context budget. The retrieval process exits before the
generator starts, so the two models can share one CUDA device.

To inspect the articles or run generation in a separate environment:

```bash
python -m wikivideoqa retrieve --config configs/local.json \
  --video /path/to/clip.mp4 --output results/articles.json
/path/to/vllm/bin/python -m wikivideoqa generate --config configs/local.json \
  --video /path/to/clip.mp4 --question "Where was the building constructed?" \
  --retrieved results/articles.json --output results/answer.json
```

## Judge an answer

The paper's semantic answer judge compares the question, reference answer
and prediction. It uses the original prompt and strict JSON parser with
[Qwen3.5-4B at the pinned revision](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a).
The protocol uses BF16, thinking disabled, temperature 0, seed 0, a 16,384-token
context, a 4,096-token output cap and batches of up to 64 answers. Malformed or
truncated judge responses count as incorrect and carry a fallback reason.
A missing prediction (JSON `null`) counts as incorrect without a judge call.

Create a separate Python 3.11 environment with the paper's CUDA 12.9
[vLLM build](https://github.com/vllm-project/vllm/releases/tag/v0.22.0).
The judge requires an NVIDIA GPU and a compatible driver.

```bash
uv venv --python 3.11 "$RUN_DIR/judge"
uv pip install --python "$RUN_DIR/judge/bin/python" \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match -r wikivideoqa/judge/requirements.txt

export PYTHONHASHSEED=0
"$RUN_DIR/judge/bin/python" -m wikivideoqa.judge \
  --answer "$RUN_DIR/results/answer.json" --reference "370 metres" \
  --output "$RUN_DIR/results/judgment.jsonl"
```

The judge downloads the pinned checkpoint by default. On an offline GPU
node, pass `--weights /path/to/pinned/snapshot` after downloading it on
a network-enabled host. For a batch, replace `--answer` and `--reference`
with `--input predictions.jsonl`. Each input row needs a unique `sample_id`
and the fields `question`, `reference` and `prediction`. The output preserves
input order and records `correct`, the raw judge response and parse status.
