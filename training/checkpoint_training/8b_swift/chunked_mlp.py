"""Bound Qwen language-MLP temporaries without splitting contrastive batches."""
import types


def chunked_forward(original, hidden, tokens):
    import torch
    if hidden.numel() // hidden.shape[-1] <= tokens:
        return original(hidden)
    shape = hidden.shape
    flat = hidden.reshape(-1, shape[-1])
    return torch.cat([original(part) for part in flat.split(tokens, dim=0)], dim=0).reshape(shape)


def install_mlp_chunking(model, tokens, expected_layers):
    if tokens <= 0:
        raise ValueError('MLP token chunk must be positive')
    count = 0
    for module in model.modules():
        if type(module).__name__ != 'Qwen3VLTextMLP':
            continue
        if hasattr(module, '_kbvqa_original_forward'):
            raise ValueError('MLP was already patched')
        original = module.forward
        module._kbvqa_original_forward = original
        def build_forward(call):
            def forward(self, hidden):
                return chunked_forward(call, hidden, tokens)
            return forward
        module.forward = types.MethodType(build_forward(original), module)
        count += 1
    if count != expected_layers:
        raise ValueError(f'Expected {expected_layers} language MLPs, patched {count}')
    return count
