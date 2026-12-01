"""Format retrieved Wikipedia articles for the generation prompt."""


def page_chunks(text, n=300):
    """Group consecutive sentences using the generation prompt's character budget."""
    from spacy.lang.en import English

    if not hasattr(page_chunks, "nlp"):
        page_chunks.nlp = English()
        page_chunks.nlp.add_pipe("sentencizer")

    passages, chunk = [], []
    length = 0
    for sentence in page_chunks.nlp(text).sents:
        if length + len(sentence) <= n:
            chunk.append(sentence.text)
            length += len(sentence)
        elif chunk:
            passages.append(" ".join(chunk))
            chunk = [sentence.text]
            length = len(sentence)
        else:
            passages.append(sentence.text)
    if chunk:
        passages.append(" ".join(chunk))
    return passages
