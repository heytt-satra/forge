"""Independent eager reference. No torch code in the model runtime."""
from pathlib import Path
import subprocess, sys
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
root = Path(sys.argv[1])
actual = float(subprocess.check_output(['build/forge', 'dump', root]))
D,H,G,M,L,V,T,_,acc = map(int, (root/'config').read_text().split()[:9])
K, d = D*G//H, D//H
probe = np.fromfile(root/'probe.bin', dtype='<f4', offset=64)[:-2]
raw, grad = np.split(probe, 2)
w = torch.tensor(raw, requires_grad=True)
index = 0


def param(a, b):
    global index
    index += a*b
    return w[index-a*b:index].view(a,b)


def norm(x):
    return F.rms_norm(x, (D,), param(1,D)[0], eps=1e-5)


def rope(x):
    angle = torch.outer(torch.arange(T), 10000.0**(-torch.arange(0,d,2)/d))
    pairs = torch.view_as_complex(x.reshape(T,-1,d//2,2))
    return torch.view_as_real(pairs * torch.polar(torch.ones_like(angle),angle)[:,None]).flatten(-2)


ids = torch.tensor(np.fromfile(root/'train.bin', dtype='<i4')[:T+1]).long()
def objective(ids):
    global index
    index = 0
    x = param(V,D)[ids[:-1]]
    for _ in range(L):
        a = norm(x)
        q = rope(a @ param(D,D))
        k = rope(a @ param(D,K)).repeat_interleave(H//G,1)
        v = (a @ param(D,K)).view(T,G,d).repeat_interleave(H//G,1)
        s = torch.einsum('thd,shd->hts',q,k) / d**.5
        p = s.masked_fill(torch.ones(T,T,dtype=torch.bool).triu(1),-torch.inf).softmax(-1)
        x = x + torch.einsum('hts,shd->thd',p,v).reshape(T,D) @ param(D,D)
        a = norm(x)
        x = x + (F.silu(a @ param(D,M)) * (a @ param(D,M))) @ param(M,D)
    return F.cross_entropy(norm(x) @ param(D,V), ids[1:])

loss = objective(ids)
(loss/acc).backward()
assert index == len(raw)
np.testing.assert_allclose(actual,loss.item(),rtol=2e-6)
np.testing.assert_allclose(grad,w.grad.numpy(),rtol=2e-4,atol=3e-6)
print(f"params={index} CUDA={actual:.8f} torch={loss.item():.8f} max_grad_error={abs(grad-w.grad.numpy()).max():.3g}")

if '--curve' in sys.argv:
    import json, math
    steps,_,rate,seed = (root/'config').read_text().split()[7:]
    steps,rate,seed = int(steps),float(rate),int(seed)
    train,valid = [torch.from_numpy(np.fromfile(root/(split+'.bin'),dtype='<i4')).long() for split in ('train','valid')]
    # Gain vectors use zero weight decay in the native optimizer.
    mask = torch.ones_like(w)
    stride = 2*D+2*D*D+2*D*K+3*M*D
    for i in range(L):
        off = V*D+i*stride
        mask[off:off+D] = 0
        off += D+2*D*D+2*D*K
        mask[off:off+D] = 0
    mask[-D*V-D:-D*V] = 0
    opt = torch.optim.AdamW([w],lr=rate,weight_decay=0,foreach=False)
    trace = []
    for step in range(steps):
        opt.zero_grad()
        for j in range(acc):
            rng = np.random.RandomState(seed+step*acc+j)
            offset = int(rng.randint(2**32,dtype=np.uint32))%(len(train)-T)
            (objective(train[offset:offset+T+1])/acc).backward()
        torch.nn.utils.clip_grad_norm_([w],1.)
        lr = rate*(.55+.45*math.cos(math.pi*step/steps))
        opt.param_groups[0]['lr']=lr
        with torch.no_grad():
            w.mul_(1-lr*.01*mask)
        opt.step()
        if step==0 or (step+1)%25==0 or step+1==steps:
            with torch.no_grad():
                losses = [objective(valid[j*T:j*T+T+1]).item() for j in range(min(16,(len(valid)-1)//T))]
            trace.append(dict(step=step+1,torch_validation=sum(losses)/len(losses)))
    ref = [json.loads(line) for line in Path(sys.argv[sys.argv.index('--curve')+1]).read_text().splitlines()]
    assert [a['step'] for a in trace]==[a['step'] for a in ref]
    for a,b in zip(trace,ref):
        a['cuda_validation']=b['validation']
        print(json.dumps(a))
        assert abs(a['torch_validation']-b['validation']) < .01
    assert trace[-1]['torch_validation'] < trace[0]['torch_validation']*.6
