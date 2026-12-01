"""Swift plugin for true global multi-positive contrastive batches."""
import json
import os
from pathlib import Path
from swift.template import register_template
from swift.template.templates.qwen import QwenTemplateMeta
from swift.loss import loss_map
from swift_video_embedding import VideoMultiPositiveTemplate, VideoMultiPositiveLoss
from embedding_batch import batch_plan
from distributed_embedding import pack_labels, global_infonce


class GlobalTemplate(VideoMultiPositiveTemplate):
    def _embedding_data_collator(self, batch, *, padding_to=None):
        result = super()._embedding_data_collator(batch, padding_to=padding_to)
        locations, _ = batch_plan([b['document_ids'] for b in batch])
        ids = [batch[i]['document_ids'][j] for i, j in locations]
        result['labels'] = pack_labels(result['labels'], ids)
        return result


class GlobalLoss(VideoMultiPositiveLoss):
    def __call__(self, outputs, labels, **kwargs):
        loss, info = global_infonce(outputs['last_hidden_state'], labels, self.temperature)
        path = os.environ.get('KBVQA_CONTRASTIVE_AUDIT')
        if path and int(os.environ.get('RANK', 0)) == 0:
            with Path(path).open('a') as stream:
                stream.write(json.dumps(info) + '\n')
        return loss


register_template(QwenTemplateMeta('kbvqa_global_multipos',
    default_system="Represent the user's input.", suffix=['<|endoftext|>'], template_cls=GlobalTemplate))
loss_map['kbvqa_global_infonce'] = GlobalLoss
