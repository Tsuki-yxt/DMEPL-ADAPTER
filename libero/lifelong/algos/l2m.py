"""L2M adapter for the instrumented DMPEL/LIBERO training pipeline.

The underlying BCFoundationL2MPolicy implements Query-Key retrieval,
LoRA-pool routing, and the original L2M loss.  This class intentionally
reuses Sequential's training/evaluation implementation so that time and
rollout statistics continue to be collected by base.py/main.py/metric.py.
"""

from libero.lifelong.algos.base import Sequential


class L2M(Sequential):
    """L2M continual-learning algorithm (non-oracle by configuration)."""

    def __init__(self, n_tasks, cfg, **policy_kwargs):
        super().__init__(n_tasks=n_tasks, cfg=cfg, **policy_kwargs)

        # These attributes are read by BCFoundationL2MPolicy when selecting
        # keys; the LoRA pool itself is managed entirely by the policy.
        self.policy.n_tasks = n_tasks
        self.policy.oracle = cfg.lifelong.oracle

        # With oracle=False, keep task_id unset so retrieval searches the
        # entire Key pool rather than restricting it to a task-specific mask.
        if not self.policy.oracle:
            self.policy.set_task_id(None)

    def start_task(self, task):
        # Reuse the instrumented Sequential initialization (optimizer,
        # GradScaler and TensorBoard).  Do not override observe(),
        # learn_one_task(), end_task(), or any evaluation method: the shared
        # base/main/metric pipeline owns timing and episode-step statistics.
        super().start_task(task)

        # Original L2M behavior: use a task mask only in oracle mode.
        # For the requested oracle=False experiment, force task_id=None.
        if self.policy.oracle:
            self.policy.set_task_id(task)
        else:
            self.policy.set_task_id(None)