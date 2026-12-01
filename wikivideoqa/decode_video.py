"""Decode the 16 uniformly sampled frames used by the native 8B retriever."""

import json
from pathlib import Path
import sys


def decode(video, output):
    import decord
    import numpy as np

    reader = decord.VideoReader(str(video), num_threads=1)
    total = len(reader)
    fps = float(reader.get_avg_fps())
    if total < 1 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid video metadata")
    indices = np.linspace(0, total - 1, 16, dtype=int).tolist()
    frames = reader.get_batch(indices).asnumpy()
    np.save(output / "frames.npy", frames, allow_pickle=False)
    metadata = dict(total_num_frames=total, fps=fps, frames_indices=indices)
    (output / "metadata.json").write_text(json.dumps(metadata) + "\n")


if __name__ == "__main__":
    decode(Path(sys.argv[1]), Path(sys.argv[2]))
