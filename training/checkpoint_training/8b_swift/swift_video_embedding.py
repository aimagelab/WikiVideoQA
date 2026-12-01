"""Load with --external_plugins; no changes to the ms-swift checkout required."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import torch
from swift.loss import BaseLoss, loss_map
from swift.template import register_template
from swift.template.templates.qwen import Qwen3VLEmbTemplate, QwenTemplateMeta

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embedding_batch import batch_plan, multi_positive_infonce
from video_sampling import install_single_frame_padding


class VideoMultiPositiveTemplate(Qwen3VLEmbTemplate):
    def replace_tag(self, media_type, index, inputs):
        if media_type == 'video':
            install_single_frame_padding()
        return super().replace_tag(media_type, index, inputs)

    def _embedding_encode(self, inputs):
        if not self.is_training:
            return super()._embedding_encode(inputs)
        if self.truncation_strategy == 'split':
            raise ValueError('Embedding examples cannot be split into token chunks')
        anchor = deepcopy(inputs.chosen)
        metadata = anchor.chat_template_kwargs.pop('kbvqa', None)
        if not metadata or metadata.get('schema') != 'kbvqa-multipos-v1':
            raise ValueError('Use prepare_embedding_data.py outputs with this template')
        if inputs.negative:
            raise ValueError('Explicit negatives are not implemented in this initial adapter')
        ids = metadata['document_ids']
        if not ids or len(ids) != len(inputs.positive):
            raise ValueError('Positive document metadata/messages are not aligned')
        try:
            anchor_encoded = self._encode_truncated(anchor)
        except Exception as error:
            audit = os.environ.get('KBVQA_VIDEO_ERRORS')
            if audit:
                with open(audit, 'a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'video_id': metadata.get('video_id'),
                                             'videos': [str(v) for v in anchor.videos],
                                             'error_type': type(error).__name__,
                                             'error': str(error)}, ensure_ascii=False) + '\n')
            raise RuntimeError(
                f"Video encoding failed: videos={anchor.videos!r}, "
                f"video_id={metadata.get('video_id')!r}: {error}"
            ) from error
        docs = [self._encode_truncated(deepcopy(p)) for p in inputs.positive]
        return {'video_encoded': anchor_encoded, 'documents_encoded': docs, 'document_ids': ids,
                'length': [anchor_encoded['length']] + [d['length'] for d in docs]}

    def _embedding_data_collator(self, batch, *, padding_to=None):
        if all('input_ids' in b for b in batch):
            return super()._embedding_data_collator(batch, padding_to=padding_to)
        if self.packing:
            raise ValueError('Packing is unsupported for multi-positive video embedding')
        locations, mask = batch_plan([b['document_ids'] for b in batch])
        examples = [b['video_encoded'] for b in batch]
        examples += [batch[i]['documents_encoded'][j] for i, j in locations]
        result = self._data_collator(deepcopy(examples), padding_to=padding_to)
        result['labels'] = torch.tensor(mask, dtype=torch.bool)
        return result


class VideoMultiPositiveLoss(BaseLoss):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        if self.is_megatron or getattr(args, 'sequence_parallel_size', 1) != 1:
            raise ValueError('This initial adapter supports ordinary Swift SFT, without sequence parallelism')
        if not getattr(args, 'prediction_loss_only', False):
            raise ValueError('Set --prediction_loss_only true; stock embedding metrics assume one positive')
        self.temperature = float(os.environ.get('INFONCE_TEMPERATURE', '0.1'))

    def __call__(self, outputs, labels, **kwargs):
        return multi_positive_infonce(outputs['last_hidden_state'], labels, self.temperature)


register_template(QwenTemplateMeta(
    'kbvqa_video_multipos', default_system="Represent the user's input.",
    suffix=['<|endoftext|>'], template_cls=VideoMultiPositiveTemplate,
))
loss_map['kbvqa_multi_positive_infonce'] = VideoMultiPositiveLoss
