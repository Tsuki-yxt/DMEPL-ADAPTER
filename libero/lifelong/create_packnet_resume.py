#!/usr/bin/env python3
"""Safely generate main_packnet_resume.py from the user's current main.py.

Task-boundary only: load completed Task 4 state + masks and restart Task 5.
Does not edit main.py or packnet.py, and never writes source run_007.
"""
from pathlib import Path
import ast
import re
import sys

ROOT = Path.cwd()
src = ROOT / 'libero/lifelong/main.py'
dst = ROOT / 'libero/lifelong/main_packnet_resume.py'
if not src.is_file():
    sys.exit(f'[ERROR] Missing {src}. Run from DMPEL root.')
if dst.exists():
    sys.exit(f'[ERROR] {dst} exists; refusing overwrite.')
s = src.read_text(encoding='utf-8')


# Guard source compatibility at generation time. The copied main must retain the
# same main function, algo variable, and result_summary lifecycle.
for required in ['create_experiment_dir(cfg)', 'cfg.shape_meta = shape_meta',
                 'result_summary = {', 'algo.learn_one_task(']:
    if required not in s:
        sys.exit(f'[ERROR] main.py lacks expected snippet: {required!r}. No changes made.')

# Import from stdlib here rather than depending on extra packages.
import_block = '''\n# Added by create_packnet_resume.py\nimport shutil as _resume_shutil\nfrom pathlib import Path as _ResumePath\n\n'''
# Place before hydra entrypoint, not inside function.
pos = s.index('@hydra.main(')
s = s[:pos] + import_block + s[pos:]

resume_block = '''    # ---- PackNet task-boundary resume: completed Task 4 -> start Task 5 ----
    if cfg.lifelong.algo != "PackNet":
        raise RuntimeError("main_packnet_resume.py is for PackNet only")
    _source = _ResumePath(os.environ.get(
        "PACKNET_RESUME_SOURCE",
        "/home/tjut_yuexiaoting/DMPEL/experiments/ckpt/lifelong/packnet/spatial/seed_100/run_007",
    )).expanduser().resolve()
    _dest = _ResumePath(cfg.experiment_dir).resolve()
    if _source == _dest:
        raise RuntimeError("Resume must use a NEW experiment directory; source must remain intact")
    if not _source.is_dir():
        raise FileNotFoundError("Source run directory missing: " + str(_source))
    _checkpoint_path = _source / "task4_model.pth"
    _result_path = _source / "result.pt"
    _timing_path = _source / "task4_training_timing.pt"
    for _p in (_checkpoint_path, _result_path, _timing_path):
        if not _p.is_file():
            raise FileNotFoundError("Missing completed-task resume prerequisite: " + str(_p))
    # Load trusted locally generated checkpoint only; PyTorch 2.x older releases
    # may not support the weights_only keyword.
    _ckpt = torch.load(str(_checkpoint_path), map_location="cpu")
    if not isinstance(_ckpt, dict) or not {"state_dict", "previous_masks"}.issubset(_ckpt):
        raise RuntimeError("Invalid PackNet checkpoint: state_dict or previous_masks missing")
    _saved = _ckpt["previous_masks"]
    if not isinstance(_saved, dict) or set(_saved) != set(algo.previous_masks):
        raise RuntimeError("Saved masks do not match the initialized PackNet layers")
    _mask_values = set()
    for _key, _mask in _saved.items():
        if _mask.shape != algo.previous_masks[_key].shape:
            raise RuntimeError("Mask shape mismatch for layer " + str(_key))
        _mask_values.update(int(x) for x in torch.unique(_mask).tolist())
    if not _mask_values.issubset(set(range(6))) or 5 not in _mask_values:
        raise RuntimeError("Unexpected Task 4 mask ids: " + str(sorted(_mask_values)))
    algo.policy.load_state_dict(_ckpt["state_dict"], strict=True)
    algo.previous_masks = {
        _idx: _mask.to(device=algo.previous_masks[_idx].device,
                       dtype=algo.previous_masks[_idx].dtype).clone()
        for _idx, _mask in _saved.items()
    }
    algo.current_masks = algo.previous_masks
    algo.current_task = 4  # next start_task(5) must allocate only mask=0
    result_summary = torch.load(str(_result_path), map_location="cpu")
    if not isinstance(result_summary, dict):
        raise RuntimeError("Saved result.pt must be a dictionary")
    for _name in ("S_fwd", "L_fwd", "S_conf_mat", "L_conf_mat"):
        if _name not in result_summary:
            raise RuntimeError("History missing field: " + _name)
    if len(result_summary["S_fwd"]) < n_tasks:
        raise RuntimeError("History shape does not match benchmark task count")
    # Keep completed-task logs and history, but never restore unfinished Task 5.
    _dest.mkdir(parents=True, exist_ok=True)
    for _i in range(5):
        for _p in _source.glob("task%d_*" % _i):
            if _p.is_file():
                _resume_shutil.copy2(str(_p), str(_dest / _p.name))
    if (_source / "timing_summary.pt").is_file():
        _resume_shutil.copy2(str(_source / "timing_summary.pt"),
                             str(_dest / "timing_summary.pt"))
    # Explicitly persist the recovered history in the NEW run.
    torch.save(result_summary, str(_dest / "result.pt"))
    print("[RESUME] source:", _source, flush=True)
    print("[RESUME] new run:", _dest, flush=True)
    print("[RESUME] restored completed tasks 0..4; next: Task 5", flush=True)
    print("[RESUME] mask ids:", sorted(_mask_values), flush=True)
    # ---- end PackNet resume ----

'''
# Find the true training loop by AST, not by a fragile exact-text snippet.
# We require the unique `for i in range(n_tasks)` whose body calls
# `algo.learn_one_task(...)`. This works with DDP guards and extra whitespace.
try:
    tree = ast.parse(s, filename=str(src))
except SyntaxError as exc:
    sys.exit(f'[ERROR] Source main.py has syntax error: {exc}')

loops = []
for node in ast.walk(tree):
    if not isinstance(node, ast.For):
        continue
    calls = [x for stmt in node.body for x in ast.walk(stmt)
             if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute)
             and x.func.attr == 'learn_one_task'
             and isinstance(x.func.value, ast.Name) and x.func.value.id == 'algo']
    if not calls:
        continue
    if (not isinstance(node.target, ast.Name) or node.target.id != 'i'
            or not isinstance(node.iter, ast.Call)
            or not isinstance(node.iter.func, ast.Name)
            or node.iter.func.id != 'range' or len(node.iter.args) != 1
            or not isinstance(node.iter.args[0], ast.Name)
            or node.iter.args[0].id != 'n_tasks'):
        sys.exit('[ERROR] Training loop found but is not for i in range(n_tasks). No changes made.')
    loops.append(node)
if len(loops) != 1:
    sys.exit(f'[ERROR] Expected one PackNet training loop; found {len(loops)}. No changes made.')

lines = s.splitlines(keepends=True)
node = loops[0]
line_index = node.lineno - 1
line = lines[line_index]
indent = line[:len(line) - len(line.lstrip())]
if not indent or not line.lstrip().startswith('for i in range(n_tasks):'):
    sys.exit('[ERROR] Training for-loop formatting not recognized. No changes made.')
# Put restoration as first statements of the same suite as the task loop.
# The restored variables (algo, result_summary, cfg) already exist by then.
indented_resume = ''.join(indent + (ln[4:] if ln.startswith('    ') else ln) if ln.strip() else ln
                          for ln in resume_block.splitlines(keepends=True))
lines[line_index] = line.replace('for i in range(n_tasks):',
                                 'for i in range(5, n_tasks):', 1)
lines.insert(line_index, indented_resume)
s = ''.join(lines)
try:
    ast.parse(s, filename=str(dst))
except SyntaxError as exc:
    sys.exit(f'[ERROR] Generated script would be invalid: {exc}')
dst.write_text(s, encoding='utf-8')
print('[PASS] Created:', dst)
print('[INFO] main.py and packnet.py are unchanged')
print('[INFO] Run using your original PackNet launch args with the new entrypoint')
