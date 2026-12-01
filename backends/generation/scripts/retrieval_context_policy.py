"""Deterministic top-three document allocation; never reads answer labels."""
import hashlib


def text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def render_retrieval_prompt(runner, prompt, question, model, template, generation):
    """Keep the supplied prompt intact, validate its content after template trim.

    The frozen renderer's question argument is the actual question, not the
    entire retrieved prompt. Escape braces only for str.format; the template
    receives exactly the original prompt bytes, including exterior whitespace.
    """
    literal = prompt.replace('{', '{{').replace('}', '}}')
    rendered = runner.render_prompt(question, model, template,
                                    dict(generation, prompt_template=literal))
    if not prompt.strip() or prompt.strip() not in rendered:
        raise ValueError('Chat template changed or dropped retrieval prompt content')
    return rendered


def documents(row):
    """Use verified character spans, never infer boundaries from blank lines."""
    if row['top_k'] != 3 or len(row['articles']) != 3 or len(row['retrieved_qids']) != 3:
        raise ValueError('Exactly three retrieved articles required')
    if row['status'] != 'ok' or row['errors'] or text_sha(row['context']) != row['context_sha256']:
        raise ValueError('Invalid source context')
    spans = row.get('article_spans')
    if not spans or len(spans) != 3:
        raise ValueError('Verified article character spans required')
    result, offset = [], 0
    for qid, article, span in zip(row['retrieved_qids'], row['articles'], spans):
        if qid != article['qid'] or span[0] != offset or span[1] <= span[0]:
            raise ValueError('Invalid article provenance/spans')
        result.append(row['context'][span[0]:span[1]])
        offset = span[1] + 2
    if offset - 2 != len(row['context']) or any(not x for x in result) or '\n\n'.join(result) != row['context']:
        raise ValueError('Article boundaries do not reconstruct the original context')
    return result


def replace_context(row, context):
    prefix = '\nGiven the context retrieved, answer the question based on the video above.\nQuestion: ' + row['question'] + '\n\n\nContext:\n\n'
    suffix = '\n\n\nIf the context does not help with the question, try to shortly answer it anyway.\nGive a short answer: '
    if row['prompt'] != prefix + row['context'] + suffix:
        raise ValueError('Unexpected source prompt template')
    return prefix + context + suffix


def allocate(lengths, budget):
    """Equal shares; redistribute unused tokens in retrieval-rank order."""
    if len(lengths) != 3 or min(lengths) < 1 or budget < 3:
        raise ValueError('Need nonempty space for all three documents')
    result = [0, 0, 0]
    remaining = min(budget, sum(lengths))
    while remaining:
        active = [i for i in range(3) if result[i] < lengths[i]]
        share = max(1, remaining // len(active))
        for i in active:
            take = min(share, lengths[i] - result[i], remaining)
            result[i] += take
            remaining -= take
            if not remaining:
                break
    return result


def fit_context(row, tokenizer, render, text_budget, *, count_rendered=None):
    """Fit text after the caller reserves visual tokens and output tokens.

    Uses original Unicode prefixes, not decode/re-encode approximations. The
    complete rendered prompt is recounted after each cut. No summarization,
    document replacement, rank changes, or changes to the question/instructions.
    """
    docs = documents(row)
    def count(prompt):
        rendered = render(prompt)
        return (count_rendered(rendered) if count_rendered is not None else
                len(tokenizer.encode(rendered, add_special_tokens=True)))
    original_count = count(row['prompt'])
    if original_count <= text_budget:
        return row['prompt'], dict(truncated=False, original_text_tokens=original_count,
            final_text_tokens=original_count, original_context_sha256=row['context_sha256'],
            final_context_sha256=row['context_sha256'])
    encoded = [tokenizer(d, add_special_tokens=False, return_offsets_mapping=True) for d in docs]
    lengths = [len(x['input_ids']) for x in encoded]
    base = count(replace_context(row, '\n\n'.join(['', '', ''])))
    budget = min(sum(lengths), text_budget - base)
    while budget >= 3:
        shares = allocate(lengths, budget)
        kept = [d[:e['offset_mapping'][n - 1][1]] for d, e, n in zip(docs, encoded, shares)]
        context = '\n\n'.join(kept)
        prompt = replace_context(row, context)
        final_count = count(prompt)
        if final_count <= text_budget:
            audit = [dict(qid=q, original_tokens=l, kept_token_prefix=n,
                          original_characters=len(d), kept_characters=len(k),
                          original_sha256=text_sha(d), kept_sha256=text_sha(k))
                     for q, l, n, d, k in zip(row['retrieved_qids'], lengths, shares, docs, kept)]
            return prompt, dict(truncated=True, original_text_tokens=original_count,
                final_text_tokens=final_count, original_context_sha256=row['context_sha256'],
                final_context_sha256=text_sha(context), documents=audit)
        budget -= max(1, final_count - text_budget)
    raise ValueError('Question, video and instructions leave no space for all three documents')
