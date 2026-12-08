"""Split the two ORIGINAL normal videos across two devices, sum, step once."""
import copy
from concurrent.futures import ThreadPoolExecutor
import torch
from .. import training as n
from ..common import RUN, write, utc

SerialTrainer = n.Trainer

def allocated():
    assert n.os.environ.get('SLURM_JOB_ID')
    assert torch.cuda.device_count() == 2
    assert all('A800' in torch.cuda.get_device_name(j) for j in range(2))
    write(RUN/'hardware'/f'{n.os.environ["SLURM_JOB_ID"]}_{n.os.getpid()}.json', dict(
        status='PASS', job=n.os.environ['SLURM_JOB_ID'], gpu_count=2,
        gpus=[torch.cuda.get_device_name(j) for j in range(2)], utc=utc()))

class TwoDeviceTrainer(SerialTrainer):
    def __init__(self, weight):
        assert weight == 0
        super().__init__(weight)
        assert torch.cuda.device_count() == 2
        self.replica = copy.deepcopy(self.model).to('cuda:1')
        self.replica_params = n.ad.role_parameters(self.replica, 'warm')
        assert self.params.keys() == self.replica_params.keys()
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.sync_parameters()

    def sync_parameters(self):
        with torch.no_grad():
            for name, p in self.params.items():
                self.replica_params[name].copy_(p)
        torch.cuda.synchronize(1)

    def restore(self, opt, state):
        progress = super().restore(opt, state)
        self.sync_parameters()
        return progress

    def video_backward(self, j, item, row):
        with torch.cuda.device(j):
            device = torch.device('cuda', j)
            model = self.model if j == 0 else self.replica
            n.ad.activate(model, 'warm')
            c, z, target = item
            prompt = c['empty_prompt'] if row['text_dropout'] else c['encoder_hidden_states'][1:]
            pred = model(hidden_states=torch.cat((z.to(device), c['hidden_states'][1:,:,16:].to(device)),2),
                encoder_hidden_states=prompt.to(device), timestep=torch.tensor([row['timestep']],device=device),
                cross_latents={k:v[len(v)//2:].to(device) for k,v in c['cross_latents'].items()},
                image_rotary_emb=n.tree(c['image_rotary_emb'],device),return_dict=False)[0]
            loss=(pred.float()-target.to(device)).square().mean()/2
            value=float(loss.detach())*2
            loss.backward()
            torch.cuda.synchronize(j)
            return value

    def update(self, row, group, opt, gate_only=False):
        assert not gate_only and self.weight == 0
        opt.zero_grad(set_to_none=True)
        for p in self.replica_params.values(): p.grad=None
        items,alpha=self.inputs(row,group)
        assert items[0][0]['camera_ids']==items[1][0]['camera_ids']
        torch.backends.cuda.matmul.allow_tf32=items[0][0]['tf32']
        torch.backends.cudnn.allow_tf32=items[0][0]['cudnn_tf32']
        for j in range(2): torch.cuda.reset_peak_memory_stats(j)
        futures=[self.pool.submit(self.video_backward,j,items[j],row) for j in range(2)]
        repairs={str(j):f.result() for j,f in enumerate(futures)}
        # Original serial implementation adds two half-loss gradients in this order.
        # Do NOT average the sum again or step the replica optimizer.
        for name,p in self.params.items():
            q=self.replica_params[name]
            if q.grad is not None:
                if p.grad is None: p.grad=q.grad.to(p).clone()
                else: p.grad.add_(q.grad.to(p))
        gradient_norm=n.norm(self.params.values())
        assert n.np.isfinite(gradient_norm) and gradient_norm>0
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in self.params.values())
        assert all(p.grad is None for model in (self.model,self.replica) for p in model.parameters() if not p.requires_grad)
        assert all(g['lr']==1e-5 for g in opt.param_groups)
        opt.step()
        self.sync_parameters()
        opt.zero_grad(set_to_none=True)
        for p in self.replica_params.values(): p.grad=None
        return dict(effective_modes=['normal','normal'], repair_losses=repairs,
            repair_mean=sum(repairs.values())/2, gradient_norm=gradient_norm,alpha_bar=float(alpha),
            consistency_weight=0.,consistency_enabled=False,consistency_receiver=None,
            transformer_forwards=2,transformer_backwards=2,optimizer_steps=1,lora_only=True,clipping=False,
            execution='two_device_two_original_videos_one_adam',gpu_count=2,
            peak_allocated_bytes_by_device=[torch.cuda.max_memory_allocated(j) for j in range(2)],**row)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--group',required=True,choices=list(n.WEIGHTS));p.add_argument('--limit',type=int,required=True)
    a=p.parse_args()
    n.Trainer=TwoDeviceTrainer;n.allocated=allocated
    return n.run(a.group,a.limit)

if __name__=='__main__': raise SystemExit(main())
