"""Data-free, stagewise parameter extraction. No dataset access in run_probe."""
import os, json, time, random
import numpy as np
import torch
from libero.lifelong.algos.base import Sequential
from torch.utils.data import DataLoader, RandomSampler
from torch import amp, nn
from libero.lifelong.utils import torch_save_model
from torch.utils.tensorboard import SummaryWriter
from libero.lifelong.metric import evaluate_one_task_success
from libero.lifelong.models.bc_foundation_shared_probe_policy import modules

MODES=('base','original','shared','private','exact','compressed','cross')
METHODS=('mean','signmax','consensus','subspace')

def compact_svd(bs,as_):
    qb,rb=torch.linalg.qr(bs,mode='reduced')
    qa,ra=torch.linalg.qr(as_.T,mode='reduced')
    u,s,vh=torch.linalg.svd(rb@ra.T,full_matrices=False)
    return qb@u,s,vh@qa.T

def truncate(w,r):
    if not torch.count_nonzero(w): return w[:,:0],w[:0,:]
    u,s,v=torch.linalg.svd(w,full_matrices=False)
    r=min(r,int((s>s[0]*1e-6).sum()))
    return u[:,:r]*s[:r],v[:r]

def extract(m,n,method='subspace',max_rank=4,min_ratio=.5):
    shared=[]; private={i:[] for i in range(n)}; report=[]
    for branch in range(2 if m.qkv else 1):
        fs=[tuple(x.cpu() for x in m.factors(i,branch)) for i in range(n)]
        b=torch.cat([x[0]/n for x in fs],1); a=torch.cat([x[1] for x in fs],0)
        u,s,v=compact_svd(b,a); diag=[]
        if method=='subspace':
            selected=[]; values=[]
            for j in range(len(s)):
                if s[j]<=max(float(s[0])*1e-6,1e-10): continue
                q=torch.stack([(u[:,j]@bi)@(ai@v[j]) for bi,ai in fs])
                ratio=float(q.abs().min()/(q.abs().max()+1e-12))
                ok=bool((q>0).all()) and ratio>=min_ratio and len(selected)<max_rank
                diag.append(dict(direction=j,projections=q.tolist(),ratio=ratio,accepted=ok))
                if ok: selected.append(j); values.append(q.min())
            bs=u[:,selected]; aa=v[selected]
            if selected: bs=bs*torch.stack(values)
        elif method=='mean':
            r=min(max_rank,int((s>s[0]*1e-6).sum())) if len(s) else 0
            bs=u[:,:r]*s[:r]; aa=v[:r]
        else:
            w=torch.stack([bi@ai for bi,ai in fs]); signs=w.sign(); vote=signs.sum(0).sign()
            if method=='signmax':
                fused=vote*torch.where(signs==vote,w.abs(),0.).amax(0)
            elif method=='consensus':
                lo=w.abs().amin(0); hi=w.abs().amax(0)
                fused=vote*lo*((signs.sum(0).abs()==n)&(lo/(hi+1e-12)>=min_ratio))
            else: raise ValueError(method)
            bs,aa=truncate(fused,max_rank)
        shared.append((bs,aa)); r=bs.shape[1]; errors=[]; energies=[]
        for i,(bi,ai) in enumerate(fs):
            br=torch.cat([bi,-bs],1); ar=torch.cat([ai,aa],0)
            ur,sr,vr=compact_svd(br,ar)
            rp=max(0,m.rank-r)
            private[i].append((ur[:,:rp]*sr[:rp],vr[:rp]))
            original=bi@ai; denom=float(original.norm())
            errors.append(float((bs@aa+private[i][-1][0]@private[i][-1][1]-original).norm())/max(denom,1e-12))
            energies.append(float((bs@aa).norm())**2/max(denom**2,1e-12))
        report.append(dict(branch=branch,original_rank=m.rank,shared_rank=r,private_target_rank=rp,relative_reconstruction_error=errors,shared_to_original_energy=energies,directions=diag))
    m.shared=shared; m.private=private
    return report

def set_mode(policy,mode,task):
    policy._probe_force=task
    for _,m in modules(policy): m.mode=mode; m.task=task
    policy.reset(); policy.eval()

def rng_snapshot():
    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

def restore_rng(s):
    random.setstate(s[0]); np.random.set_state(s[1]); torch.set_rng_state(s[2])
    if s[3] is not None: torch.cuda.set_rng_state_all(s[3])

@torch.no_grad()
def run_probe(algo,benchmark,stage):
    policy=algo.policy; layers=modules(policy); cfg=algo.cfg; n=stage+1
    rng=rng_snapshot(); was_training=policy.training
    methods=list(cfg.lifelong.methods) if n>1 else []
    modes=list(cfg.lifelong.rollout_modes)
    if set(methods)-set(METHODS) or set(modes)-set(MODES): raise ValueError('Unknown probe method or mode')
    out=algo.experiment_dir; path=os.path.join(out,f'probe_stage{stage}_results.json')
    results={'stage':stage,'note':'parameter-only extraction; oracle expert selection; rollout seed reset; no historical demonstrations used by probe','reference':{},'methods':{}}
    def save():
        with open(path+'.tmp','w') as f: json.dump(results,f,indent=2,allow_nan=False)
        os.replace(path+'.tmp',path)
    def rollout(mode,t,expert=None):
        seed=int(cfg.seed); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        set_mode(policy,mode,t if expert is None else expert)
        ts=time.perf_counter()
        sr=evaluate_one_task_success(cfg=cfg,algo=algo,task=benchmark.get_task(t),task_emb=benchmark.get_task_emb(t),task_id=t,sim_states=None,task_str='')
        print(f'[probe] stage={stage} mode={mode} task={t} expert={expert} SR={sr}',flush=True)
        return {'success_rate':float(sr),'seconds':time.perf_counter()-ts}
    try:
        for mode in ('base','original'):
            if mode in modes:
                results['reference'][mode]={}
                for t in range(n): results['reference'][mode][str(t)]=rollout(mode,t); save()
        if 'cross' in modes:
            results['reference']['cross']={}
            for e in range(n):
                for t in range(n):
                    if e==t: continue
                    results['reference']['cross'][f'expert{e}_task{t}']=rollout('original',t,e); save()
        for method in methods:
            start=time.perf_counter(); report={}; factors={}
            for name,m in layers:
                report[name]=extract(m,n,method,int(cfg.lifelong.shared_rank),float(cfg.lifelong.min_ratio))
                factors[name]={'shared':m.shared,'private':m.private}
                # Keep runtime copies on GPU, avoiding transfer at every control step.
                device=m.base.weight.device
                m.shared=[(b.to(device),a.to(device)) for b,a in m.shared]
                m.private={i:[(b.to(device),a.to(device)) for b,a in f] for i,f in m.private.items()}
            torch.save(factors,os.path.join(out,f'probe_stage{stage}_{method}_factors.pt'))
            entry={'layers':report,'extraction_sec':time.perf_counter()-start,'rollout':{}}
            results['methods'][method]=entry; save()
            for mode in ('shared','private','exact','compressed'):
                if mode not in modes: continue
                entry['rollout'][mode]={}
                for t in range(n): entry['rollout'][mode][str(t)]=rollout(mode,t); save()
    finally:
        for _,m in layers: m.mode='original'; m.shared=None; m.private={}
        policy._probe_force=None; policy.reset(); policy.train(was_training); restore_rng(rng)


class SharedProbe(Sequential):
    """Independent sequential training; probe extraction never sees datasets."""
    def learn_one_task(self, dataset, task_id, benchmark, result_summary):
        cfg = self.cfg
        if cfg.use_ddp or cfg.data.task_group_size != 1:
            raise ValueError("SharedProbe supports single GPU and task_group_size=1")
        if task_id >= cfg.lifelong.max_tasks:
            # Fallback for unmodified main.py: previous stage result.pt already saved.
            print("[probe] configured task limit reached", flush=True)
            raise SystemExit(0)
        if cfg.debug_no_eval:
            raise ValueError("SharedProbe requires rollout evaluation; debug_no_eval must be false")
        start = time.perf_counter()
        self.current_task = task_id
        # main.py generic branch loads pretrained checkpoint BEFORE this call.
        self.policy.init_probe()
        if self.policy.pool_size != task_id:
            raise RuntimeError("Expert library out of sequence; resume is not implemented")
        self.policy.add_expert()
        self.policy.register_task_embedding(task_id, benchmark.get_task_emb(task_id))
        self.policy._probe_force = task_id
        for _, m in modules(self.policy):
            m.task = task_id
            m.mode = 'original'
        params = [p for p in self.policy.parameters() if p.requires_grad]
        opt_name = cfg.train.optimizer.name.split('.')[-1]
        self.optimizer = getattr(torch.optim, opt_name)(params, **dict(cfg.train.optimizer.kwargs))
        self.scaler = amp.GradScaler()

        # loader = DataLoader(
        #     dataset, 
        #     batch_size=cfg.train.batch_size,
        #     sampler=RandomSampler(dataset),
        #     num_workers=cfg.train.num_workers,
        #     persistent_workers=cfg.train.num_workers > 0
        # )
        import multiprocessing as mp
        import robomimic.utils.obs_utils as ObsUtils

        print(
            "[probe] multiprocessing start method:",
            mp.get_start_method(allow_none=True)
        )

        print(
            "[probe] OBS_KEYS_TO_MODALITIES:",
            ObsUtils.OBS_KEYS_TO_MODALITIES
        )

        assert ObsUtils.OBS_KEYS_TO_MODALITIES is not None, (
            "robomimic observation modalities "
            "are not initialized in the parent process"
        )
        num_workers = int(self.cfg.train.num_workers)

        loader = DataLoader(
            dataset,
            batch_size=self.cfg.train.batch_size,
            num_workers=num_workers,
            sampler=RandomSampler(dataset),
            persistent_workers=(num_workers > 0),
            multiprocessing_context=(
                "fork" if num_workers > 0 else None
            ),
        )
        self.scheduler = None
        if cfg.train.scheduler is not None:
            sc = cfg.train.scheduler
            kw = dict(sc.kwargs)
            name = sc.name.split('.')[-1]
            if name == 'OneCycleLR':
                kw.update(epochs=cfg.train.n_epochs, steps_per_epoch=len(loader))
                if isinstance(kw.get('max_lr'), (list, tuple)):
                    kw['max_lr'] = cfg.train.optimizer.kwargs['lr']
            self.scheduler = getattr(torch.optim.lr_scheduler, name)(self.optimizer, **kw)
        path = os.path.join(self.experiment_dir, f'task{task_id}_model.pth')
        writer = SummaryWriter(log_dir=os.path.join(self.experiment_dir,'tblog',str(task_id)))
        losses, successes, epochs, memories = [], [], [], []
        best = -1.; best_idx = 0; best_factors = None
        train_sec = zero_sec = rollout_sec = 0.
        def sync():
            if torch.cuda.is_available(): torch.cuda.synchronize()
        print(f'[probe] task={task_id} demos={getattr(dataset,"n_demos","unknown")} trainable={sum(p.numel() for p in params)}',flush=True)
        try:
            for epoch in range(cfg.train.n_epochs + 1):
                self.policy.train(epoch > 0)
                sync(); t0 = time.perf_counter(); total = 0.
                for data in loader:
                    data = self.map_tensor_to_device(data)
                    with torch.set_grad_enabled(epoch > 0), amp.autocast('cuda',dtype=torch.float16):
                        loss = self.policy.compute_loss(data)
                    if epoch > 0:
                        self.optimizer.zero_grad(set_to_none=True)
                        self.scaler.scale(self.loss_scale * loss).backward()
                        if cfg.train.grad_clip is not None:
                            self.scaler.unscale_(self.optimizer)
                            nn.utils.clip_grad_norm_(params,cfg.train.grad_clip)
                        self.scaler.step(self.optimizer); self.scaler.update()
                        if self.scheduler is not None: self.scheduler.step()
                    total += float(loss.detach())
                sync(); elapsed = time.perf_counter()-t0
                if epoch: train_sec += elapsed
                else: zero_sec += elapsed
                avg = total / len(loader)
                mem = torch.cuda.max_memory_allocated()/2**30 if torch.cuda.is_available() else 0.
                writer.add_scalar('bc/train_loss',avg,epoch)
                print(f'[info] # Batch: {len(loader)} | Epoch: {epoch} | train loss: {avg:.4f} | compute time: {elapsed/60:.2f} min | Memory utilization: {mem:.3f} GiB',flush=True)
                if epoch % cfg.eval.eval_every == 0 or epoch == cfg.train.n_epochs:
                    self.policy.eval(); sync(); t0=time.perf_counter()
                    key=f'k{task_id}_e{epoch//cfg.eval.eval_every}'
                    sim=result_summary.get(key) if cfg.eval.save_sim_states else None
                    sr=float(evaluate_one_task_success(cfg=cfg,algo=self,task=benchmark.get_task(task_id),task_emb=benchmark.get_task_emb(task_id),task_id=task_id,sim_states=sim,task_str=''))
                    sync(); rollout_sec+=time.perf_counter()-t0
                    losses.append(avg); successes.append(sr); epochs.append(epoch); memories.append(mem)
                    writer.add_scalar('success_rate',sr,epoch)
                    if sr>best:
                        best=sr; best_idx=len(successes)-1
                        best_factors=[p.detach().cpu().clone() for p in params]
                    print(f'[info] Epoch: {epoch} | succ: {sr:.4f} | best succ: {best:.4f}',flush=True)
            with torch.no_grad():
                for param,val in zip(params,best_factors): param.copy_(val.to(param.device))
            # Full expert library, including frozen history; never rely on learnable_only.
            torch_save_model(self.policy,path,cfg=cfg)
            torch.save(self.policy._probe_embeddings,os.path.join(self.experiment_dir,'probe_task_embeddings.pt'))
            torch.save({name:{'A':[a.detach().cpu() for a in m.A_pool], 'B':[b.detach().cpu() for b in m.B_pool]} for name,m in modules(self.policy)},os.path.join(self.experiment_dir,f'probe_task{task_id}_experts.pt'))
            torch.save(dict(epochs=np.array(epochs),success=np.array(successes),training_loss=np.array(losses),peak_memories=np.array(memories)),os.path.join(self.experiment_dir,f'task{task_id}_auc.log'))
            t0=time.perf_counter()
            run_probe(self,benchmark,task_id)
            probe_sec=time.perf_counter()-t0
            self.last_timing=dict(pure_bc_training_sec=train_sec,epoch0_loss_pass_sec=zero_sec,periodic_rollout_eval_sec=rollout_sec,shared_probe_sec=probe_sec,learn_one_task_wall_sec=time.perf_counter()-start)
            print('[timing]',self.last_timing,flush=True)
            successes[best_idx:]=[successes[best_idx]]*(len(successes)-best_idx)
            losses[best_idx:]=[losses[best_idx]]*(len(losses)-best_idx)
            return float(np.mean(successes)),float(np.mean(losses))
        finally:
            writer.close()
            self.policy._probe_force=None
            self.policy.reset()
