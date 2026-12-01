"""Keep real single-frame MP4s usable through explicit, audited temporal padding."""
import json
from io import BytesIO
import os
from pathlib import Path
import warnings


def install_single_frame_padding():
    from qwen_vl_utils import vision_process
    reader = vision_process.VIDEO_READER_BACKENDS['decord']
    if getattr(reader, '_kbvqa_single_frame', False):
        return

    # qwen_vl_utils falls back to torchvision on *any* Decord exception.
    # torchvision.io.read_video materializes every frame before sampling and
    # can exhaust even 128 GB on a broken/long video. Never use it in training.
    def reject_full_decode(ele):
        raise RuntimeError(f"Decord could not sample video {ele['video']!r}; "
                           'refusing unbounded torchvision full-video decode')

    vision_process.VIDEO_READER_BACKENDS['torchvision'] = reject_full_decode

    def read_video(ele):
        # Swift replaces ele['video'] with a BytesIO which Decord consumes.
        # Keep the original source and isolate that mutation from fetch_video.
        source = ele['video']
        if hasattr(source, 'read'):
            position = source.tell()
            source.seek(0)
            payload = source.read()
            source.seek(position)
            source = payload

        def fresh_source():
            return BytesIO(source) if isinstance(source, (bytes, bytearray)) else source

        try:
            return reader({**ele, 'video': fresh_source()})
        except ValueError as error:
            # Handle only the upstream rejection of an actual one-frame input.
            if 'nframes should in interval [2, 1]' not in str(error):
                raise
            import decord
            import torch
            video = decord.VideoReader(fresh_source())
            if len(video) != 1:
                raise
            fps = float(video.get_avg_fps())
            if not 0 < fps < float('inf'):
                raise ValueError(f"Invalid source FPS for {ele['video']}") from error
            frames = torch.from_numpy(video.get_batch([0, 0]).asnumpy()).permute(0, 3, 1, 2)
            event = {'video_path': str(ele['video']), 'source_frames': 1,
                     'sampled_indices': [0, 0], 'source_fps': fps,
                     'action': 'repeat_only_source_frame_for_temporal_patch'}
            audit = os.environ.get('KBVQA_VIDEO_AUDIT')
            if audit:
                with Path(audit).open('a') as stream:
                    stream.write(json.dumps(event) + '\n')
            warnings.warn(f"Single-frame temporal padding: {ele['video']}", stacklevel=2)
            return frames, {'fps': fps, 'frames_indices': [0, 0],
                            'total_num_frames': 1, 'video_backend': 'decord'}, 2 * fps

    read_video._kbvqa_single_frame = True
    vision_process.VIDEO_READER_BACKENDS['decord'] = read_video
