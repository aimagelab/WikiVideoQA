"""Named, coupled KB/embedder/index profiles; no ML dependencies."""
import json
from pathlib import Path
import hashlib


def verified_index_alias(kb_path, manifest_path):
    """Accept a relocated normalized corpus only after a recorded text audit."""
    from retrieval_kb import source_signature
    certificate = Path(kb_path).parent / 'index_compatibility.json'
    if not certificate.is_file():
        return False
    audit = json.loads(certificate.read_text())
    return (audit.get('status') == 'complete'
            and audit.get('kb_signature') == source_signature(kb_path)
            and audit.get('summary_projection_equal') is True
            and hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
            in audit.get('index_manifest_sha256', []))

MODELS = {
    'qwen3vl8B': 'Qwen/Qwen3-VL-Embedding-8B',
    'qwen3vl2B': 'Qwen/Qwen3-VL-Embedding-2B',
}


def load_catalog(path):
    return json.loads(Path(path).read_text())


def resolve_profile(name, catalog_path, require_index=True):
    catalog = load_catalog(catalog_path)
    if name not in catalog['profiles']:
        raise ValueError(f'Unknown retrieval profile {name!r}; choose from {", ".join(catalog["profiles"])}')
    profile = catalog['profiles'][name]
    kb = catalog['knowledge_bases'][profile['kb']]
    embedder = profile['embedder']
    if embedder not in MODELS:
        raise ValueError(f'Unsupported embedder: {embedder}')
    kb_path = Path(profile.get('kb_path') or kb['path'])
    if not kb_path.is_file():
        raise ValueError(f'{name}: missing KB: {kb_path}')
    index_dir = profile.get('index_dir')
    result = {'WIKI_KB': str(kb_path)}
    if not require_index:
        return result
    if index_dir is None:
        raise ValueError(f'{name}: index not calculated/registered for this KB and embedder. '
                         'Build it and register its directory in retrieval_profiles.json; no fallback index is used.')
    index_dir = Path(index_dir)
    index = index_dir / profile.get('index_file', 'kb_hnsw.index')
    mapping = index_dir / profile.get('map_file', 'id_map.json')
    manifest_path = index_dir / 'manifest.json'
    for path in (index, mapping, manifest_path):
        if not path.is_file():
            raise ValueError(f'{name}: missing index artifact: {path}')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'complete':
        raise ValueError(f'{name}: index manifest does not declare status=complete')
    if manifest.get('model') != MODELS[embedder]:
        raise ValueError(f'{name}: index model differs from registered embedder')
    if embedder == 'qwen3vl2B':
        if (manifest.get('dimension') != 2048 or manifest.get('key_type') != 'qid'
                or manifest.get('max_seq_length') != profile.get('max_seq_length')
                or manifest.get('model_commit') != profile.get('model_revision')):
            raise ValueError(f'{name}: 2B index dimension/key/context/revision differs')
    # Existing title/summary indexes declare the exact KB path in their manifest.
    recorded_kb = manifest.get('inputs', {}).get('kb', {}).get('path') or manifest.get('kb_path')
    alias = verified_index_alias(kb_path, manifest_path)
    if recorded_kb and Path(recorded_kb).resolve() != kb_path.resolve() and not alias:
        raise ValueError(f'{name}: index manifest points to a different KB: {recorded_kb}')
    if manifest.get('kb_manifest_sha256') and not alias:
        kb_manifest = kb_path.parent / 'manifest.json'
        if not kb_manifest.is_file() or hashlib.sha256(kb_manifest.read_bytes()).hexdigest() != manifest['kb_manifest_sha256']:
            raise ValueError(f'{name}: KB manifest differs from index provenance')
    result.update(INDEX_PATH=str(index), INDEX_PATH_JSON=str(mapping))
    return result
