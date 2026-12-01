"""Framework-independent batch plan plus multi-positive contrastive objective."""


def batch_plan(document_ids):
    """Return unique document locations and a query-by-document positive mask.

    Document identity is the SHA256 of the exact text input. This also handles
    different QIDs with identical text and documents shared across video groups.
    """
    locations, columns = [], {}
    for i, ids in enumerate(document_ids):
        if not ids:
            raise ValueError('Every video must have at least one positive')
        for j, doc_id in enumerate(ids):
            if doc_id not in columns:
                columns[doc_id] = len(locations)
                locations.append((i, j))
    mask = [[False] * len(locations) for _ in document_ids]
    for i, ids in enumerate(document_ids):
        for doc_id in ids:
            mask[i][columns[doc_id]] = True
    return locations, mask


def multi_positive_infonce(embeddings, positive_mask, temperature=0.1):
    """Mean positive log-probability per video; negatives are local to this batch.

    embeddings: [all video queries, all unique documents], normalized here.
    Unlike log(sum(exp(positives))), each annotated positive contributes equally.
    A one-document batch is valid but provides no contrastive signal.
    """
    import math
    import torch
    import torch.nn.functional as F
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    mask = positive_mask.to(device=embeddings.device, dtype=torch.bool)
    if mask.ndim != 2 or mask.shape[0] == 0 or not mask.any(dim=1).all():
        raise ValueError('Expected a nonempty positive mask for every query')
    queries, documents = mask.shape
    if embeddings.ndim != 2 or len(embeddings) != queries + documents:
        raise ValueError('Embedding order/shape differs from the batch contract')
    embeddings = F.normalize(embeddings.float(), dim=-1)
    logits = embeddings[:queries] @ embeddings[queries:].T / temperature
    log_probs = F.log_softmax(logits, dim=-1)
    return -(log_probs.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)).mean()
