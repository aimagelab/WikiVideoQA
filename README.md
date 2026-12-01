<h1 align="center"><img src="assets/logo.png" width="50" height="30" align="middle" alt="">&nbsp; WikiVideoQA: Linking Videos to Encyclopedic Knowledge</h1>

<p align="center">
  <a href="https://aimagelab.github.io/WikiVideoQA/"><img src="assets/link-project.svg" height="44" alt="Project page"></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2612.04507"><img src="assets/link-arxiv.svg" height="44" alt="Read the paper on arXiv"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/aimagelab/WikiVideoQA"><img src="assets/link-dataset.svg" height="44" alt="Hugging Face dataset"></a>
</p>

<p align="center">
  💬 <strong>108,541 Q&amp;A pairs</strong>
  &nbsp;·&nbsp;
  🎬 <strong>13,104 videos</strong>
  &nbsp;·&nbsp;
  📚 <strong>200K and 2M Wikipedia pages</strong>
</p>

[![WikiVideoQA teaser showing video question–answer examples, dataset statistics, and model results](assets/dataset-overview.png)](assets/dataset-overview.png)

*Who invented the skating spin in the clip?* **WikiVideoQA** is a dataset for questions like this. Models identify an entity in a Wikimedia Commons video and retrieve facts about it from Wikipedia to answer the question.

This repository includes the training, indexing, and inference pipeline, along with the semantic answer judge used in the paper.

## Get the inputs

- [WikiVideoQA Parquet dataset](https://huggingface.co/datasets/aimagelab/WikiVideoQA) and [retrieval adapters](https://huggingface.co/collections/aimagelab/wikivideoqa-6b0d6f7f2cbcb3cea9ecd5d5) on Hugging Face.
- **Knowledge bases, prebuilt indexes, and training positives** in the [91.1 GB ZIP archive](https://huggingface.co/datasets/aimagelab/WikiVideoQA/blob/main/kb_videoqa_retrieval_v1_20261127_r5.zip), under [Files and versions on Hugging Face](https://huggingface.co/datasets/aimagelab/WikiVideoQA/tree/main).
- **Local videos**, downloaded from each row's `video_url`. For training, store each decoded clip as `<split_video_id>.mp4`.

Follow the [setup guide](PIPELINE.md#set-up-the-data-and-environments) to install the runtimes, download the pinned models and configure the retrieval bundle. The [smoke test](PIPELINE.md#try-a-test-question) runs the full pipeline on one question from the released dataset.

## Answer a question

From the repository root, in the retrieval environment:

```bash
python -m wikivideoqa infer \
  --config configs/local.json \
  --video /path/to/clip.mp4 \
  --question "What is the scientific name of the animal shown?" \
  --output results/answer.json
```

The output contains the answer, ranked Wikidata IDs, distances and the full text of the retrieved documents. The `retrieve` and `generate` commands expose the same inference stages independently.

## Guides

- [Pipeline setup and commands](PIPELINE.md)
- [Semantic answer judge used in the paper](PIPELINE.md#judge-an-answer)
