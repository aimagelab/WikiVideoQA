"""Text-only retrieval KBs; large E-VQA corpora use a read-only SQLite cache."""
import argparse
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import sqlite3

FIELDS = ('wikipedia_content', 'wikipedia_summary', 'section_texts', 'section_titles', 'canonical_text_source', 'canonical_page_qid', 'qid', 'wikidata_id',
          'wikipedia_url', 'title', 'wikipedia_title')


def page_text(entry):
    """Return the article, never a separately stored summary plus the article."""
    content = entry.get('wikipedia_content')
    if isinstance(content, str) and content.strip():
        return content
    sections = entry.get('section_texts') or []
    if isinstance(sections, str):
        return sections
    # Legacy pages injected by evqa_final_pipeline stored summary + full article.
    # The explicit Article marker distinguishes them from genuine E-VQA sections.
    if entry.get('section_titles') == ['', 'Article'] and len(sections) == 2:
        return sections[1]
    return '\n\n'.join(section for section in sections if isinstance(section, str) and section.strip())


def normalize_entry(entry):
    """Uniform text fields without changing the corpus or genuine section order."""
    result = dict(entry)
    result['wikipedia_content'] = page_text(entry)
    summary = entry.get('wikipedia_summary')
    if not isinstance(summary, str):
        sections = entry.get('section_texts') or []
        summary = sections[0] if isinstance(sections, list) and sections else ''
    result['wikipedia_summary'] = summary if isinstance(summary, str) else ''
    if entry.get('section_titles') == ['', 'Article']:
        result['section_texts'] = [result['wikipedia_content']]
        result['section_titles'] = ['Article']
    return result


def source_signature(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {'path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def cache_path(path, cache_root=None):
    user_cache = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    root = Path(cache_root or os.environ.get('KBVQA_KB_CACHE') or user_cache / 'wikivideoqa' / 'kb')
    digest = hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:16]
    return root / f'{Path(path).stem}_{digest}.sqlite'


class SQLiteKB(Mapping):
    """Keep the full corpus on disk and deserialize only requested pages."""
    def __init__(self, path, source):
        self.connection = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
        self.connection.execute('PRAGMA cache_size=-32768')
        metadata = dict(self.connection.execute('SELECT key,value FROM metadata'))
        recorded = json.loads(metadata['source'])
        current = source_signature(source)
        # Published releases can hard-link the immutable corpus and its cache.
        same_file = (Path(recorded['path']).exists()
                     and os.path.samefile(recorded['path'], source)
                     and all(recorded[k] == current[k] for k in ('size', 'mtime_ns')))
        publication = Path(source).parent / 'cache_manifest.json'
        published = False
        if publication.is_file():
            binding = json.loads(publication.read_text())
            published = (binding.get('kb_signature') == current
                         and binding.get('original_kb_signature') == recorded
                         and binding.get('cache_signature') == source_signature(path))
        if recorded != current and not same_file and not published:
            self.connection.close()
            raise ValueError('Retrieval KB cache is stale; rebuild it before inference')
        self.count = int(metadata['count'])
        self.key_type = metadata.get('key_type')

    def __getitem__(self, key):
        row = self.connection.execute('SELECT entry FROM pages WHERE key=?', (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        return json.loads(row[0])

    def __contains__(self, key):
        return self.connection.execute('SELECT 1 FROM pages WHERE key=?', (key,)).fetchone() is not None

    def __iter__(self):
        for row in self.connection.execute('SELECT key FROM pages'):
            yield row[0]

    def __len__(self):
        return self.count

    def close(self):
        self.connection.close()


def build_cache(path, cache_root=None):
    import fcntl
    import ijson
    path = Path(path)
    destination = cache_path(path, cache_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            try:
                existing = SQLiteKB(destination, path)
                existing.close()
                return destination
            except ValueError:
                pass
        signature = source_signature(path)
        temporary = destination.with_suffix(f'.building.{os.getpid()}')
        connection = sqlite3.connect(temporary)
        try:
            connection.execute('PRAGMA journal_mode=OFF')
            connection.execute('PRAGMA synchronous=OFF')
            connection.execute('PRAGMA cache_size=-32768')
            connection.execute('CREATE TABLE pages (key TEXT PRIMARY KEY, entry TEXT NOT NULL) WITHOUT ROWID')
            connection.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            count = 0
            batch = []
            with path.open('rb') as handle:
                for key, entry in ijson.kvitems(handle, '', use_float=True):
                    payload = {field: entry[field] for field in FIELDS if field in entry}
                    batch.append((key, json.dumps(payload, ensure_ascii=False)))
                    count += 1
                    if len(batch) == 1000:
                        connection.executemany('INSERT INTO pages VALUES (?,?)', batch)
                        connection.commit()
                        batch.clear()
                    if count % 250000 == 0:
                        print(f'Cached {count} pages', flush=True)
            if batch:
                connection.executemany('INSERT INTO pages VALUES (?,?)', batch)
            if signature != source_signature(path):
                raise RuntimeError('KB changed while building its text cache')
            connection.executemany('INSERT INTO metadata VALUES (?,?)',
                                   [('source', json.dumps(signature)), ('count', str(count))])
            manifest_path=path.parent/'manifest.json'
            if manifest_path.is_file():
                key_type=json.loads(manifest_path.read_text()).get('key_type')
                if key_type:
                    connection.execute('INSERT INTO metadata VALUES (?,?)',('key_type',key_type))
            connection.commit()
        finally:
            connection.close()
        temporary.replace(destination)
    return destination


def load_retrieval_kb(path):
    path = Path(path)
    if path.stat().st_size < 1024**3:
        with path.open() as handle:
            return json.load(handle)
    cache = path.with_suffix('.text.sqlite')
    if not cache.is_file():
        cache = cache_path(path)
    if not cache.is_file():
        raise FileNotFoundError(f'Build the disk-backed KB first: python src/retrieval_kb.py --build {path}')
    return SQLiteKB(cache, path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path)
    args = parser.parse_args()
    print(build_cache(args.build, args.cache_root), flush=True)
