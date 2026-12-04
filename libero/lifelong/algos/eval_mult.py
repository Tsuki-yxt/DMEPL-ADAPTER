#!/usr/bin/env python3
"""Rollout-only Joint evaluation; run in the server's dmpel environment.

Uses the existing instrumented DMPEL metric.py. No training or loss evaluation.
Default: 10 Spatial tasks, 20 episodes/task, five parallel environments, 600 steps.
"""
import argparse
import inspect
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='/home/tjut_yuexiaoting/DMPEL')
    parser.add_argument('--checkpoint-dir', default='/home/tjut_yuexiaoting/DMPEL-main/experiments/ckpt/lifelong/joint/spatial/seed_100/run_011')
    parser.add_argument('--checkpoint-name', default='multitask_model.pth')
    parser.add_argument('--output-dir', help='Must not exist; default: timestamped directory under checkpoint-dir')
    parser.add_argument('--gpu', default='0', help='Physical GPU ID, exposed as cuda:0')
    parser.add_argument('--seed', type=int, default=None, help='Default: original config seed')
    parser.add_argument('--check-only', action='store_true', help='Validate interfaces and load model, without rollout or result writes')
    args = parser.parse_args()

    # Must precede torch, EGL, and LIBERO imports (also inherited by workers).
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    project = Path(args.project_root).resolve()
    if not (project / 'libero/lifelong/metric.py').is_file():
        raise FileNotFoundError('Invalid project root: ' + str(project))
    sys.path.insert(0, str(project))
    os.chdir(str(project))

    import numpy as np
    import torch
    from easydict import EasyDict
    import robomimic.utils.obs_utils as ObsUtils
    from libero.libero.benchmark import get_benchmark
    from libero.lifelong.algos import get_algo_class
    from libero.lifelong import metric
    from libero.lifelong.utils import control_seed, get_task_embs, safe_device

    if project not in Path(metric.__file__).resolve().parents:
        raise RuntimeError('Wrong LIBERO import: ' + metric.__file__)
    required = {'record_episode_details', 'training_task_id', 'evaluation_stage'}
    if not required.issubset(inspect.signature(metric.evaluate_one_task_success).parameters):
        raise RuntimeError('metric.py lacks per-episode instrumentation; no evaluation started.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing an unintended CPU evaluation.')

    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    checkpoint = checkpoint_dir / args.checkpoint_name
    cfg = EasyDict(json.loads((checkpoint_dir / 'config.json').read_text()))
    if cfg.lifelong.algo.lower() != 'multitask':
        raise ValueError('Expected original Multitask config')
    if cfg.benchmark_name.lower() != 'libero_spatial' or cfg.data.task_group_size != 1:
        raise ValueError('This script expects ten ungrouped LIBERO-Spatial tasks')
    if not cfg.get('shape_meta'):
        raise ValueError('Original config must contain shape_meta')
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    output = Path(args.output_dir).resolve() if args.output_dir else checkpoint_dir / ('eval_only_multitask_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    if output.exists():
        raise FileExistsError('Refusing to overwrite output directory: ' + str(output))
    cfg.seed = args.seed if args.seed is not None else cfg.seed
    cfg.device = 'cuda:0'
    cfg.use_ddp = False
    cfg.experiment_dir = str(output)
    cfg.eval.update(dict(eval=True, batch_size=64, num_workers=16, n_eval=20,
                         eval_every=2, max_steps=600, use_mp=True, num_procs=5,
                         save_sim_states=False))
    control_seed(cfg.seed)
    ObsUtils.initialize_obs_utils_with_obs_specs({'obs': cfg.data.obs.modality})
    benchmark = get_benchmark(cfg.benchmark_name)(cfg.data.task_order_index)
    if benchmark.n_tasks != 10:
        raise ValueError('Expected exactly ten benchmark tasks')
    descriptions = [benchmark.get_task(i).language for i in range(10)]
    benchmark.set_task_embs(get_task_embs(cfg, descriptions))

    algo = get_algo_class(cfg.lifelong.algo)(10, cfg)
    # These are the user's trusted local checkpoints, containing configuration objects.
    payload = torch.load(str(checkpoint), map_location='cpu', weights_only=False)
    if 'state_dict' not in payload:
        raise ValueError('Expected a full Joint checkpoint with state_dict')
    algo.policy.load_state_dict(payload['state_dict'], strict=True)
    del payload
    algo = safe_device(algo, cfg.device)
    algo.current_task = -1  # Joint, not continual Task 9.
    algo.eval()
    print('[eval-only] Strict model load passed:', checkpoint, flush=True)
    print('[eval-only] metric implementation:', metric.__file__, flush=True)
    print('[eval-only] GPU:', torch.cuda.get_device_name(0), flush=True)
    print('[eval-only] tasks=0..9; 20 episodes/task; env_num=5; max_steps=600', flush=True)
    if args.check_only:
        print('[check-only] Finished; no rollout or output files written.', flush=True)
        return

    output.mkdir(parents=True, exist_ok=False)
    (output / 'eval_config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        successes = metric.evaluate_success(cfg, algo, benchmark, list(range(10)), result_summary=None)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    details = getattr(algo, '_last_final_episode_evaluation', None)
    if not details or len(details.get('per_task', {})) != 10:
        raise RuntimeError('Evaluation did not return ten tasks of episode details')
    # Generic metric labels all-task evaluations as training_task=9. Correct it for Joint.
    details['training_task'] = -1
    details['training_mode'] = 'joint'
    for task in details['per_task'].values():
        records = task['episode_records']
        if len(records) != 20 or len(task['group_records']) != 4:
            raise RuntimeError('Expected 20 episodes and four groups per task')
        for r in records:
            r['training_task'] = -1
            if r['executed_steps'] != r['group_stop_step']:
                raise RuntimeError('Unexpected group stopping semantics')
    torch.save(details, output / 'final_episode_evaluation.pt')
    result = dict(mode='evaluation_only', method='Multitask', seed=int(cfg.seed),
                  checkpoint_path=str(checkpoint), benchmark_name=cfg.benchmark_name,
                  evaluated_task_ids=list(range(10)), success_rates=np.asarray(successes),
                  mean_success_rate=float(np.mean(successes)), evaluation_total_time=elapsed,
                  final_episode_evaluation=details)
    torch.save(result, output / 'eval_only_result.pt')

    # Human-readable complete 200-row table; averages are per task, not per group.
    lines = ['# Multitask final rollout details', '',
             'Units: step. — means no success / no successful samples. Averages are task-wide.', '',
             '|Task|Group|Rollout|Success|First success|Executed|Group stop|Post-success|Task mean first success|Task mean executed|Task mean post-success|',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    def fmt(x):
        return '—' if x is None else str(round(float(x), 3))
    for i in range(10):
        task = details['per_task']['task_' + str(i)]
        s = task['episode_summary']
        for r in task['episode_records']:
            values = [f'T{i}', f"G{r['group_index']+1}", f"R{r['episode_index']%5+1}",
                      str(r['success']), str(r['first_success_step']) if r['success'] else '—',
                      str(r['executed_steps']), str(r['group_stop_step']), str(r['post_success_steps']),
                      fmt(s['mean_first_success_step_success_only']),
                      fmt(s['mean_executed_steps_all_episodes']),
                      fmt(s['mean_post_success_steps_success_only']) if s['success_count'] else '—']
            lines.append('|' + '|'.join(values) + '|')
        print(f'Task {i}: success_rate={float(successes[i]):.4f}', flush=True)
    (output / 'episode_steps.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'[eval-only] mean success rate={np.mean(successes):.4f}; wall={elapsed:.3f}s', flush=True)
    print('[eval-only] Saved results:', output, flush=True)


if __name__ == '__main__':
    main()
