"""Media preparation and local Qwen3.5 inference."""

from contextlib import contextmanager
import datetime as dt
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / 'configs/inference/catalog.json'


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False).encode()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(value if isinstance(value, bytes) else canonical(value) + b'\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


@contextmanager
def lock(path, wait=False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def versions(names):
    return {name: importlib.metadata.version(name) for name in names}


def load_model(catalog_path, key):
    catalog = read_json(catalog_path)
    model = next(x for x in catalog['models'] if x['key'] == key)
    return catalog, model


def uniform_indices(total, count=64):
    if total < 1 or count < 2:
        raise ValueError('Video must have at least one decoded frame')
    return [i * (total - 1) // (count - 1) for i in range(count)]


def prepare_video(video, cache, policy):
    import av
    from PIL import Image, ImageOps
    key = video['media_key']
    dest = Path(cache) / key
    with lock(Path(cache) / (key + '.lock'), wait=True):
        if (dest / 'manifest.json').exists():
            verify_media(dest, video, policy)
            return dest
        if file_hash(video['path']) != video['sha256']:
            raise ValueError('Source video changed')
        # Decode twice: first count real frames (container counts may be wrong),
        # then keep only selected frames. This bounds RAM for long videos.
        total = 0
        with av.open(video['path']) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            fps = float(stream.average_rate or 0)
            for _ in container.decode(stream):
                total += 1
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('Invalid frame rate; no invented timestamps')
        indices = uniform_indices(total)
        wanted = set(indices)
        images, times = {}, {}
        with av.open(video['path']) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            for index, frame in enumerate(container.decode(stream)):
                if index in wanted:
                    images[index] = ImageOps.pad(frame.to_image().convert('RGB'),
                                                (policy['cell_size'],) * 2,
                                                method=Image.Resampling.LANCZOS, color='black')
                    times[index] = float(frame.time) if frame.time is not None else None
        if set(images) != wanted or file_hash(video['path']) != video['sha256']:
            raise ValueError('Decode incomplete or source changed')
        tmp = Path(tempfile.mkdtemp(prefix='.' + key, dir=cache))
        try:
            files = {}
            for i, idx in enumerate(indices):
                name = f'frame_{i:02d}.png'
                images[idx].save(tmp / name, format='PNG', compress_level=6)
                files[name] = file_hash(tmp / name)
            size = policy['cell_size']
            for i in range(16):
                sheet = Image.new('RGB', (size * 2, size * 2))
                for j in range(4):
                    sheet.paste(images[indices[4*i+j]], ((j % 2)*size, (j // 2)*size))
                name = f'sheet_{i:02d}.png'
                sheet.save(tmp / name, format='PNG', compress_level=6)
                files[name] = file_hash(tmp / name)
            manifest = {'source_sha256': video['sha256'], 'policy': policy, 'files': files,
                        'indices': indices, 'timestamps_pts': [times[x] for x in indices],
                        'metadata': {'fps': fps, 'duration': total / fps, 'total_num_frames': total,
                                     'frames_indices': indices, 'video_backend': 'pyav',
                                     'do_sample_frames': False},
                        'versions': versions(['av', 'numpy', 'Pillow'])}
            atomic(tmp / 'manifest.json', manifest)
            # An interrupted incomplete directory is never treated as ready.
            if dest.exists():
                raise ValueError('Incomplete media directory exists: ' + str(dest))
            tmp.rename(dest)
        except BaseException:
            shutil.rmtree(tmp)
            raise
        return dest


def verify_media(dest, video, policy, *, verify_bytes=True):
    manifest = read_json(dest / 'manifest.json')
    if manifest['source_sha256'] != video['sha256'] or manifest['policy'] != policy:
        raise ValueError('Media source/policy mismatch')
    expected_names = {f'frame_{i:02d}.png' for i in range(64)} | {f'sheet_{i:02d}.png' for i in range(16)}
    if set(manifest['files']) != expected_names or len(manifest['indices']) != 64:
        raise ValueError('Media must contain exactly 64 frames and 16 sheets')
    if verify_bytes:
        for name, expected in manifest['files'].items():
            if file_hash(dest / name) != expected:
                raise ValueError('Media bytes changed: ' + name)
    return manifest


def render_prompt(question, model, template, generation):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=['jinja2.ext.loopcontrols'])
    def fail(message):
        raise ValueError(message)
    env.globals['raise_exception'] = fail
    day = dt.datetime.fromisoformat(generation['template_date'])
    env.globals['strftime_now'] = lambda fmt: day.strftime(fmt)
    env.filters['tojson'] = lambda obj, **kwargs: json.dumps(obj, ensure_ascii=False, **kwargs)
    question_text = generation['prompt_template'].format(question=question)
    content = [{'type': 'video'}, {'type': 'text', 'text': question_text}]
    text = env.from_string(template).render(
        messages=[{'role': 'user', 'content': content}], add_generation_prompt=True,
        tools=None, builtin_tools=[], **model['template_kwargs'], **model['special_tokens'])
    if model['video_placeholder'] not in text or question not in text:
        raise ValueError('Chat template dropped the video or question')
    return text


def video_input(frames, metadata):
    if len(frames) != 64 or len(metadata['frames_indices']) != 64:
        raise ValueError('Exactly 64 frame slots required')
    return (frames, dict(metadata, do_sample_frames=False))


def answer_text(raw, finish_reason):
    if not isinstance(raw, str):
        return None, 'nontext_response'
    if finish_reason == 'length':
        return None, 'truncated'
    # Disabled-thinking templates may still echo an empty thinking prefix.
    raw = re.sub(r'^\s*<think>\s*</think>\s*', '', raw)
    if '<think>' in raw or ('</think>' in raw):
        return None, 'unexpected_reasoning'
    answer = raw.strip()
    return (answer, 'ok') if answer else (None, 'empty_response')


class LocalBackend:
    def __init__(self, config):
        os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
        os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        os.environ['PYTHONHASHSEED'] = str(config['generation']['seed'])
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        self.runtime = versions(['vllm', 'torch', 'transformers', 'numpy', 'Pillow', 'av', 'jinja2'])
        if self.runtime['vllm'].split('+')[0] != config['runtime']['vllm']:
            raise ValueError('Use the pinned vLLM version: ' + config['runtime']['vllm'])
        if f'{sys.version_info.major}.{sys.version_info.minor}' != config['runtime']['lock_python']:
            raise ValueError('Use the Python minor version of the resolved runtime lock')
        for name, expected in config['runtime']['resolved_packages'].items():
            if importlib.metadata.version(name) != expected:
                raise ValueError('Runtime package differs from frozen resolution: ' + name)
        import torch
        from vllm import LLM, SamplingParams
        m = config['model']
        if not torch.cuda.is_available():
            raise ValueError('Run inference inside a GPU allocation')
        self.runtime['gpu'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        self.runtime['cuda'] = torch.version.cuda
        self.runtime['python'] = sys.version
        self.runtime['packages'] = {d.metadata['Name']: d.version
                                    for d in importlib.metadata.distributions() if d.metadata['Name']}
        self.runtime['drivers'] = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).splitlines()
        self.runtime['gpu_compute_capability'] = [list(torch.cuda.get_device_capability(i))
                                                  for i in range(torch.cuda.device_count())]
        required_gpus = m['tensor_parallel_size']
        if torch.cuda.device_count() < min(required_gpus, 4):
            raise ValueError('Insufficient allocated GPUs for the frozen parallelism')
        self.model = m
        extra = {}
        if 'max_num_batched_tokens' in m:
            extra['max_num_batched_tokens'] = m['max_num_batched_tokens']
        self.llm = LLM(model=m['hf_id'], revision=m['revision'], tokenizer_revision=m['revision'],
                       trust_remote_code=m['trust_remote_code'], dtype='bfloat16',
                       seed=config['generation']['seed'], max_model_len=m['max_model_len'],
                       tensor_parallel_size=m['tensor_parallel_size'],
                       pipeline_parallel_size=m['pipeline_parallel_size'],
                       distributed_executor_backend='ray' if m['nodes'] > 1 else 'mp',
                       max_num_seqs=1, enable_prefix_caching=False, enforce_eager=True,
                       gpu_memory_utilization=0.90, generation_config='vllm',
                       limit_mm_per_prompt={'video': {'count': 1, 'num_frames': 64,
                                                      'width': 448, 'height': 448}, 'image': 0},
                       mm_processor_kwargs=m['mm_processor_kwargs'], **extra)
        self.tokenizer = self.llm.get_tokenizer()
        self.params = SamplingParams(temperature=0, top_p=1, top_k=-1,
                                     seed=config['generation']['seed'],
                                     max_tokens=m['max_new_tokens'],
                                     skip_special_tokens=True)

    def generate(self, request, media_dir, manifest):
        import numpy as np
        from PIL import Image
        frames = np.stack([np.array(Image.open(media_dir / f'frame_{i:02d}.png').convert('RGB'))
                           for i in range(64)])
        item = {'prompt': request['prompt'],
                'multi_modal_data': {'video': video_input(frames, manifest['metadata'])}}
        result = self.llm.generate([item], self.params, use_tqdm=False)[0]
        out = result.outputs[0]
        return {'text': out.text, 'token_ids': list(out.token_ids),
                'finish_reason': out.finish_reason, 'stop_reason': out.stop_reason,
                'request_id': result.request_id,
                'usage': {'input_tokens': len(result.prompt_token_ids or []),
                          'output_tokens': len(out.token_ids)}}
