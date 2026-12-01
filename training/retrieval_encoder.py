"""Inference with the exact Swift model, template and LoRA layout used in training."""
import gc
import json
from pathlib import Path


class RetrievalEncoder:
    def __init__(self, launch, trained=True, add_eos=True):
        import torch
        import swift_video_embedding  # registers the training template and safe decoder
        from swift.model import get_model_processor
        from swift.template import get_template
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file

        self.torch = torch
        self.dimension = launch.get('dimension', 2048)
        self.add_eos = add_eos
        self.model, processor = get_model_processor(
            launch['base_model'], model_type='qwen3_vl_emb', task_type='embedding',
            torch_dtype=torch.bfloat16, attn_impl='sdpa', device_map='cuda',
        )
        self.adapter_tensors_verified = 0
        if trained:
            self.model = PeftModel.from_pretrained(self.model, launch['adapter'], is_trainable=False)
            stored = load_file(str(Path(launch['adapter']) / 'adapter_model.safetensors'))
            loaded = get_peft_model_state_dict(self.model)
            if stored.keys() != loaded.keys():
                raise ValueError('Inference adapter keys differ from the trained checkpoint')
            for key, value in stored.items():
                if not torch.equal(value, loaded[key].detach().cpu()):
                    raise ValueError(f'Inference adapter tensor differs: {key}')
            self.adapter_tensors_verified = len(stored)
        self.model.eval()
        self.template = get_template(
            processor, template_type='kbvqa_video_multipos', max_length=8192,
            truncation_strategy='right', padding_side='right',
        )
        self.template.set_mode('transformers')
        # Qwen's collator computes multimodal RoPE positions through the model.
        self.template.model = self.model
        self.signature = dict(
            implementation='swift-training-template', base_revision=launch['revision'],
            adapter_sha256=launch['adapter_sha256'] if trained else None,
            template='kbvqa_video_multipos', system="Represent the user's input.",
            max_length=8192, truncation='right', dtype='bfloat16', attention='sdpa',
            pooling='last-token', normalization='float32-L2', fps=2, max_frames=16,
            min_frames=2, video_max_token_num=256,
            append_endoftext=add_eos,
        )

    def encode_rows(self, rows):
        from swift.utils import to_device
        torch = self.torch
        encoded = [self.template.encode(dict(row, add_eos=self.add_eos)) for row in rows]
        for row in encoded:
            row.pop('template_inputs', None)
        inputs = to_device(self.template.data_collator(encoded), self.model.device)
        inputs.pop('labels', None)
        with torch.inference_mode():
            _, inputs = self.template.pre_forward_hook(self.model, None, inputs)
            vectors = self.model(**inputs)['last_hidden_state'].float()
            if vectors.ndim != 2 or vectors.shape != (len(rows), self.dimension):
                raise ValueError(f'Unexpected embedding shape: {tuple(vectors.shape)}')
            vectors = torch.nn.functional.normalize(vectors, dim=-1)
            if not torch.isfinite(vectors).all():
                raise ValueError('Nonfinite inference embedding')
        return vectors.cpu().numpy()

    def texts(self, texts):
        """Only CUDA OOM reduces the batch; no KB document is silently skipped."""
        rows = [dict(messages=[dict(role='user', content=text)]) for text in texts]
        try:
            return self.encode_rows(rows)
        except self.torch.cuda.OutOfMemoryError:
            if len(texts) == 1:
                raise
            gc.collect()
            self.torch.cuda.empty_cache()
        import numpy as np
        middle = len(texts) // 2
        return np.concatenate([self.texts(texts[:middle]), self.texts(texts[middle:])])
