"""Apply the trained language LoRA to the original SentenceTransformers encoder."""
from contextlib import contextmanager
import json
from pathlib import Path


def install_lora(model, checkpoint):
    """Map all Swift tensors explicitly; retain their float32 PEFT inference dtype."""
    import torch
    from safetensors.torch import load_file
    config = json.loads((Path(checkpoint)/'adapter_config.json').read_text())
    for key in ('use_dora', 'use_rslora', 'fan_in_fan_out', 'lora_bias'):
        if config.get(key):
            raise ValueError('Unsupported adapter option: '+key)
    if (config.get('bias') != 'none' or config.get('modules_to_save')
            or config.get('rank_pattern') or config.get('alpha_pattern')):
        raise ValueError('Adapter requires additional trained parameters')
    weights = load_file(str(Path(checkpoint)/'adapter_model.safetensors'))
    modules = dict(model.named_modules())
    state = {'enabled': True, 'hooks': [], 'verified_tensors': 0}
    used = set()
    for key, a in weights.items():
        if not key.endswith('.lora_A.weight'):
            continue
        source = key.removesuffix('.lora_A.weight')
        prefix = 'base_model.model.model.'
        if not source.startswith(prefix):
            raise ValueError('Unexpected Swift adapter prefix: '+key)
        name = source[len(prefix):]
        if not name.startswith('language_model.'):
            raise ValueError('Expected language-only adapter: '+name)
        module = modules[name]
        bkey = source+'.lora_B.weight'
        b = weights[bkey]
        rank = config['r']
        if (not isinstance(module, torch.nn.Linear) or tuple(a.shape) != (rank,module.in_features)
                or tuple(b.shape) != (module.out_features,rank)):
            raise ValueError('Adapter/module dimension mismatch: '+name)
        aa = a.to(device=module.weight.device)
        bb = b.to(device=module.weight.device)
        if not torch.equal(aa.cpu(),a) or not torch.equal(bb.cpu(),b):
            raise ValueError('Adapter tensor transfer failed: '+name)
        scale = config['lora_alpha']/rank
        def hook(layer, args, output, aa=aa, bb=bb, scale=scale):
            if not state['enabled']:
                return output
            x = args[0].to(aa.dtype)
            delta = torch.nn.functional.linear(torch.nn.functional.linear(x,aa),bb)*scale
            return (output+delta).to(output.dtype)
        state['hooks'].append(module.register_forward_hook(hook))
        used.update((key,bkey))
    if used != set(weights) or len(used) != 504:
        raise ValueError('Not every trained adapter tensor was applied')
    state['verified_tensors'] = len(used)
    return state


class NativeLoraEncoder:
    def __init__(self, launch):
        import torch
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(launch['model'], revision=launch['revision'], device='cuda',
            model_kwargs={'torch_dtype':torch.bfloat16, 'attn_implementation':'flash_attention_2',
                'low_cpu_mem_usage':True, 'key_mapping':{
                    r'^model\.language_model\.':'language_model.',r'^model\.visual\.':'visual.'}})
        if self.model[0].auto_model.config._commit_hash != launch['revision']:
            raise ValueError('Wrong base revision')
        self.adapter = install_lora(self.model[0].auto_model, launch['adapter'])
        self.model.eval()
        self.model.max_seq_length = 32768
        self.signature = dict(implementation='native-sentence-transformers-with-unmerged-language-lora',
            model=launch['model'], revision=launch['revision'], adapter_sha256=launch['adapter_sha256'],
            adapter_tensors_verified=504, frames=16, max_seq_length=32768, document_max_length=8192,
            dtype='bfloat16', attention='flash_attention_2', normalization='historical-model.encode-default',
            processing_kwargs={'do_sample_frames':False,'input_data_format':'channels_last'},
            prompts=self.model.prompts, default_prompt_name=self.model.default_prompt_name)

    @contextmanager
    def disabled(self):
        previous = self.adapter['enabled']
        self.adapter['enabled'] = False
        try:
            yield
        finally:
            self.adapter['enabled'] = previous

    def texts(self, texts):
        import torch
        self.model.max_seq_length = 8192
        try:
            return self.model.encode(texts,batch_size=8,normalize_embeddings=True,
                convert_to_numpy=True,show_progress_bar=False).astype('float32')
        except torch.cuda.OutOfMemoryError:
            if len(texts) == 1:
                raise
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            import numpy as np
            mid = len(texts)//2
            return np.concatenate([self.texts(texts[:mid]), self.texts(texts[mid:])])
        finally:
            self.model.max_seq_length = 32768

    def video(self, frames, metadata):
        import torch
        from transformers.video_utils import VideoMetadata
        with torch.inference_mode():
            return self.model.encode([{'video':{'array':frames,'video_metadata':VideoMetadata(**metadata)}}],
                batch_size=1, normalize_embeddings=True, convert_to_numpy=True,show_progress_bar=False,
                processing_kwargs={'video':{'do_sample_frames':False,'input_data_format':'channels_last'}}).astype('float32')
