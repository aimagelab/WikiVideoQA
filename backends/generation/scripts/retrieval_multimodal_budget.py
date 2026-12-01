"""Count Qwen video and text tokens before loading generation weights."""


class MultimodalCounter:
    def __init__(self, config, runner, tokenizer_path):
        from transformers import AutoTokenizer
        from vllm.config import ModelConfig
        from vllm.multimodal import MULTIMODAL_REGISTRY

        self.runner = runner
        self.model = model = config["model"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, trust_remote_code=model["trust_remote_code"], local_files_only=True,
        )
        self.tokenizer.model_max_length = 10**9
        model_config = ModelConfig(
            model=model["hf_id"], revision=model["revision"],
            tokenizer_revision=model["revision"], trust_remote_code=model["trust_remote_code"],
            dtype="bfloat16", seed=config["generation"]["seed"],
            max_model_len=model["max_model_len"], enforce_eager=True,
            generation_config="vllm", mm_processor_kwargs=model["mm_processor_kwargs"],
            limit_mm_per_prompt={"video": {"count": 1, "num_frames": 64,
                                         "width": 448, "height": 448}, "image": 0},
        )
        self.processor = MULTIMODAL_REGISTRY.create_processor(model_config, tokenizer=self.tokenizer)

    def bind_media(self, frames, manifest):
        video = self.runner.video_input(frames, manifest["metadata"])
        self.mm_items = self.processor.info.parse_mm_data({"video": video})
        self.cache = {}

    def __call__(self, prompt):
        if prompt not in self.cache:
            processed = self.processor(
                prompt, self.mm_items, hf_processor_mm_kwargs=self.model["mm_processor_kwargs"],
            )
            self.cache[prompt] = len(processed["prompt_token_ids"])
        return self.cache[prompt]
