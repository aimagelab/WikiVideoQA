"""Cross-rank multi-positive InfoNCE with differentiable document gathering."""
import hashlib


def id_words(value):
    raw = bytes.fromhex(value)
    if len(raw) != 32:
        raw = hashlib.sha256(value.encode()).digest()
    return [int.from_bytes(raw[i:i + 8], 'big', signed=True) for i in range(0, 32, 8)]


def pack_labels(mask, document_ids):
    import torch
    b, d = mask.shape
    labels = torch.zeros((b + d, 1 + max(d, 4)), dtype=torch.long)
    labels[:b, 1:1 + d] = mask.long()
    labels[b:, 0] = 1
    labels[b:, 1:5] = torch.tensor([id_words(x) for x in document_ids])
    return labels


def global_infonce(embeddings, labels, temperature=0.1):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.distributed.nn.functional import all_gather as gather_grad
    b = int((labels[:, 0] == 0).sum().item())
    d = len(labels) - b
    if not b or not d or len(embeddings) != b + d:
        raise ValueError('Invalid distributed embedding batch')
    mask = labels[:b, 1:1 + d].bool()
    if not mask.any(1).all():
        raise ValueError('A query has no positive document')
    ids = labels[b:, 1:5]
    query, docs = embeddings[:b], embeddings[b:]
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    world = dist.get_world_size() if distributed else 1
    if distributed:
        size = torch.tensor([b, d], device=embeddings.device, dtype=torch.long)
        sizes = [torch.empty_like(size) for _ in range(world)]
        dist.all_gather(sizes, size)
        sizes = [x.tolist() for x in sizes]
        max_d = max(x[1] for x in sizes)
        padded = F.pad(docs, (0, 0, 0, max_d - d))
        if torch.is_grad_enabled():
            gathered_docs = gather_grad(padded)
        else:
            gathered_docs = [torch.empty_like(padded) for _ in range(world)]
            dist.all_gather(gathered_docs, padded)
        padded_ids = F.pad(ids, (0, 0, 0, max_d - d))
        gathered_ids = [torch.empty_like(padded_ids) for _ in range(world)]
        dist.all_gather(gathered_ids, padded_ids)
        docs = torch.cat([x[:n[1]] for x, n in zip(gathered_docs, sizes)])
        all_ids = torch.cat([x[:n[1]] for x, n in zip(gathered_ids, sizes)])
        global_b = sum(x[0] for x in sizes)
    else:
        all_ids, global_b = ids, b
    # Exact SHA256 identity; identical/shared documents occur once globally.
    unique, positions = {}, []
    for i, words in enumerate(all_ids.detach().cpu().tolist()):
        key = tuple(words)
        if key not in unique:
            unique[key] = len(positions)
            positions.append(i)
    local_to_global = [unique[tuple(words)] for words in ids.detach().cpu().tolist()]
    global_mask = torch.zeros((b, len(positions)), dtype=torch.bool, device=embeddings.device)
    global_mask[:, local_to_global] = mask
    docs = docs[positions]
    logits = F.normalize(query.float(), dim=-1) @ F.normalize(docs.float(), dim=-1).T / temperature
    per_query = -(F.log_softmax(logits, -1).masked_fill(~global_mask, 0).sum(1)
                  / global_mask.sum(1))
    # DDP averages parameter gradients; all_gather's backward sums remote
    # document contributions. This scale also handles unequal query counts.
    loss = per_query.sum() * world / global_b
    return loss, {'global_queries': global_b, 'global_documents': len(positions),
                  'local_queries': b, 'local_documents': d, 'world_size': world}
