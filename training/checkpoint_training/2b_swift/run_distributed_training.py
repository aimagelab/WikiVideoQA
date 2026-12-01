#!/usr/bin/env python3
"""One DDP qualification/training stage; independent, auditable per-rank results."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--batch', type=int, required=True)
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    stage = root / args.stage
    stage.mkdir(exist_ok=True)
    rank = int(os.environ.get('RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    report_path = stage / f'result.rank{rank}.json'
    report = {'status': 'running', 'rank': rank, 'world_size': world,
              'batch_per_gpu': args.batch, 'global_batch': args.batch * world}
    write(report_path, report)
    os.environ['KBVQA_VIDEO_ERRORS'] = str(stage / f'video_errors.rank{rank}.jsonl')
    os.environ['KBVQA_VIDEO_AUDIT'] = str(stage / f'video_padding.rank{rank}.jsonl')
    os.environ['KBVQA_CONTRASTIVE_AUDIT'] = str(stage / 'contrastive_batches.jsonl')
    started = time.monotonic()
    try:
        import torch
        import torch.distributed as dist
        import swift_distributed_embedding
        from swift.pipelines.train.sft import SwiftSft
        from transformers import TrainerCallback

        class Audit(TrainerCallback):
            def on_train_begin(self, args, state, control, model=None, **kw):
                self.start = state.global_step
                self.initial = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
                if not self.initial or any('lora_' not in n or '.visual.' in n for n in self.initial):
                    raise RuntimeError('Unexpected trainable parameters')
                self.steps = 0
                self.nonzero = 0
                torch.cuda.reset_peak_memory_stats()

            def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
                grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
                norms = torch.stack([g.detach().float().norm() for g in grads])
                good = torch.isfinite(norms).all().long()
                if dist.is_initialized():
                    dist.all_reduce(good, op=dist.ReduceOp.MIN)
                if not good.item():
                    raise RuntimeError('Nonfinite distributed gradients')
                norm = norms.norm().item()
                self.steps += 1
                self.nonzero += int(norm > 0)
                with (stage / f'gradient_audit.rank{rank}.jsonl').open('a') as stream:
                    stream.write(json.dumps({'step': state.global_step + 1, 'gradient_norm': norm,
                        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}) + '\n')

            def on_epoch_end(self, args, state, control, **kw):
                control.should_save = True

        class Pipeline(SwiftSft):
            def train(self, trainer):
                audit = Audit()
                trainer.add_callback(audit)
                result = super().train(trainer)
                if trainer.state.global_step != trainer.state.max_steps or not audit.nonzero:
                    raise RuntimeError('Incomplete training or zero gradients')
                changed = sum(not torch.equal(p.detach().cpu(), audit.initial[n])
                              for n, p in trainer.model.named_parameters() if n in audit.initial)
                if not changed:
                    raise RuntimeError('No LoRA parameter updated')
                # Every train call must have contrasted the intended global batch
                # (except the final partial batch). Rank 0 audits actual loss inputs.
                report.update(status='complete', global_step=trainer.state.global_step,
                    optimizer_updates=audit.steps, changed_adapter_tensors=changed,
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    checkpoint=result.get('last_model_checkpoint'),
                    elapsed_seconds=time.monotonic() - started)
                write(report_path, report)
                return result

        config = json.loads((root / 'base_config.json').read_text())
        config.update(per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
                      output_dir=str(stage / 'output'), run_name=root.name + '-' + args.stage,
                      dataset=str(root / ('train.jsonl' if args.full else 'stress.jsonl')),
                      val_dataset=str(root / ('val.jsonl' if args.full else 'stress_val.jsonl')))
        if not args.full:
            config.update(max_steps=6, eval_strategy='steps', eval_steps=6,
                          save_steps=6, logging_steps=1, dataset_shuffle=False,
                          train_dataloader_shuffle=False, report_to='none')
        if rank == 0:
            write(stage / 'config.json', config)
        cli = []
        for key, value in config.items():
            cli.extend(['--' + key, str(value).lower() if isinstance(value, bool) else str(value)])
        Pipeline(cli).main()
    except BaseException as error:
        report.update(status='failed', error=str(error), traceback=traceback.format_exc(),
                      elapsed_seconds=time.monotonic() - started)
        write(report_path, report)
        raise


if __name__ == '__main__':
    main()
