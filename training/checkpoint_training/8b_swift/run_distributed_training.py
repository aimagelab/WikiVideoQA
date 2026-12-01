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
    parser.add_argument('--first-epoch-checkpoint-only', action='store_true')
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
    if args.first_epoch_checkpoint_only:
        if not args.full:
            raise ValueError('First-epoch export requires the full training data')
        if any((stage / 'output').glob('checkpoint-*')):
            raise FileExistsError('Use a fresh 8B training run to export one checkpoint')
    try:
        import torch
        import torch.distributed as dist
        import swift_distributed_embedding
        from swift.pipelines.train.sft import SwiftSft
        from transformers import TrainerCallback

        class Audit(TrainerCallback):
            def on_train_begin(self, args, state, control, model=None, **kw):
                if first_epoch_step is not None and state.max_steps != 237:
                    raise ValueError('Expected 237 optimizer steps for the three-epoch 8B run')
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
                if first_epoch_step is not None:
                    control.should_save = state.global_step == first_epoch_step
                else:
                    control.should_save = True

            def on_save(self, args, state, control, **kw):
                if first_epoch_step is not None and state.global_step == first_epoch_step:
                    if dist.is_initialized():
                        dist.barrier()
                    control.should_training_stop = True

        class Pipeline(SwiftSft):
            def train(self, trainer):
                chunk_tokens = int(os.environ.get('KBVQA_MLP_CHUNK_TOKENS', '0'))
                if chunk_tokens:
                    from chunked_mlp import install_mlp_chunking
                    count = install_mlp_chunking(trainer.model, chunk_tokens,
                        json.loads((root / 'manifest.json').read_text())['expected_adapter_tensors']//14)
                    report.update(mlp_chunk_tokens=chunk_tokens, chunked_mlp_layers=count)
                    if rank == 0:
                        print('Language MLP chunking:',count,'layers,',chunk_tokens,'tokens per chunk',flush=True)
                audit = Audit()
                trainer.add_callback(audit)
                result = super().train(trainer)
                target_step = first_epoch_step if first_epoch_step is not None else trainer.state.max_steps
                if trainer.state.global_step != target_step or not audit.nonzero:
                    raise RuntimeError('Incomplete training or zero gradients')
                changed = sum(not torch.equal(p.detach().cpu(), audit.initial[n])
                              for n, p in trainer.model.named_parameters() if n in audit.initial)
                if not changed:
                    raise RuntimeError('No LoRA parameter updated')
                # Every train call must have contrasted the intended global batch
                # (except the final partial batch). Rank 0 audits actual loss inputs.
                checkpoint = result.get('last_model_checkpoint')
                if first_epoch_step is not None:
                    expected = stage / 'output' / f'checkpoint-{first_epoch_step}'
                    if set(expected.parent.glob('checkpoint-*')) != {expected} or any(
                            not (expected / name).is_file()
                            for name in ('adapter_config.json', 'adapter_model.safetensors')):
                        raise RuntimeError('Expected only the first-epoch LoRA checkpoint')
                    checkpoint = str(expected)
                report.update(status='complete', global_step=trainer.state.global_step,
                    planned_optimizer_steps=trainer.state.max_steps,
                    optimizer_updates=audit.steps, changed_adapter_tensors=changed,
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    checkpoint=checkpoint,
                    elapsed_seconds=time.monotonic() - started)
                write(report_path, report)
                return result

        config = json.loads((root / 'base_config.json').read_text())
        first_epoch_step = None
        if args.first_epoch_checkpoint_only:
            if config['num_train_epochs'] != 3 or config['learning_rate'] != 1e-5:
                raise ValueError('Expected the three-epoch 8B recipe with learning rate 1e-5')
            first_epoch_step = 79
            # DefaultFlowCallback skips periodic and final saves. Audit requests
            # a single save at the end of the first epoch.
            config.update(save_strategy='no', save_only_model=True)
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
