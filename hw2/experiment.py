"""Offline PyTorch reproduction of Super-Convergence Figure 1a.
Also embedded in reproduce.ipynb; CLI: python experiment.py --root .
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import pickle
import random
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EXPERIMENTS = {
    'baseline': dict(steps=80000, policy='step', max_lr=0.35, bn_momentum=0.001),
    'super': dict(steps=10000, policy='triangle', max_lr=3.0, bn_momentum=0.05),
    'low_lr': dict(steps=10000, policy='triangle', max_lr=0.35, bn_momentum=0.05),
}

def learning_rate(step, cfg):
    if cfg['policy'] == 'step':
        return 0.35 * (0.1 ** ((step >= 50000) + (step >= 70000)))
    position = step / max(cfg['steps'] - 1, 1)
    return 0.1 + (cfg['max_lr'] - 0.1) * (1 - abs(2 * position - 1))

class Block(nn.Module):
    def __init__(self, channels, momentum, down=False):
        super().__init__()
        self.down = down
        self.c1 = nn.Conv2d(channels, channels, 3, stride=2 if down else 1, padding=1)
        self.b1 = nn.BatchNorm2d(channels, eps=1e-5, momentum=momentum)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.b2 = nn.BatchNorm2d(channels, eps=1e-5, momentum=momentum)
    def forward(self, x):
        y = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        skip = F.avg_pool2d(x, 3, 2, ceil_mode=True) if self.down else x
        y = F.relu(y + skip)
        return torch.cat((y, torch.zeros_like(y)), 1) if self.down else y

class ResNet56(nn.Module):
    """Author prototxt: sum then concatenate zeros at stage transitions."""
    def __init__(self, momentum=0.05):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1),
                                  nn.BatchNorm2d(16, eps=1e-5, momentum=momentum), nn.ReLU())
        blocks = [Block(16, momentum) for _ in range(9)]
        blocks += [Block(16, momentum, down=True)] + [Block(32, momentum) for _ in range(8)]
        blocks += [Block(32, momentum, down=True)] + [Block(64, momentum) for _ in range(8)]
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(64, 10)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(m.bias)
        nn.init.uniform_(self.fc.weight, -np.sqrt(3/64), np.sqrt(3/64))
        nn.init.zeros_(self.fc.bias)
    def forward(self, x):
        return self.fc(self.blocks(self.stem(x)).mean((2, 3)))

class CaffeSGD(torch.optim.Optimizer):
    """Caffe stores LR inside momentum history, unlike torch.optim.SGD.
    Convolution biases: lr_mult=2, decay_mult=0, as in author prototxt.
    """
    def __init__(self, model):
        conv_weight, conv_bias, other = [], [], []
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                conv_weight.append(module.weight)
                conv_bias.append(module.bias)
            elif isinstance(module, nn.Linear):
                conv_weight.append(module.weight)
                conv_bias.append(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                other.extend(module.parameters(recurse=False))
        super().__init__([dict(params=conv_weight, multiplier=1., wd=1e-4),
                          dict(params=[p for p in conv_bias if p is not None], multiplier=2., wd=0.),
                          dict(params=other, multiplier=1., wd=1e-4)], dict(lr=0.1, momentum=0.9))
    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.add(p, alpha=group['wd'])
                state = self.state[p]
                if 'history' not in state:
                    state['history'] = torch.zeros_like(p)
                state['history'].mul_(group['momentum']).add_(grad, alpha=group['lr'] * group['multiplier'])
                p.sub_(state['history'])


def read_data(root, device):
    directory = Path(root) / 'data' / 'cifar-10-batches-py'
    def read(files):
        batches = []
        labels = []
        for file in files:
            with open(directory / file, 'rb') as f:
                d = pickle.load(f, encoding='bytes')
            batches.append(d[b'data'].reshape(-1, 3, 32, 32))
            labels.extend(d[b'labels'])
        return torch.from_numpy(np.concatenate(batches)).to(device), torch.tensor(labels, device=device)
    train_x, train_y = read([f'data_batch_{i}' for i in range(1, 6)])
    test_x, test_y = read(['test_batch'])
    # Caffe's mean.binaryproto is a per-pixel training mean; keep raw 0..255 scale.
    mean = train_x.float().mean(0, keepdim=True)
    assert train_x.shape == (50000, 3, 32, 32) and test_x.shape == (10000, 3, 32, 32)
    return train_x, train_y, test_x, test_y, mean

@torch.inference_mode()
def evaluate(model, data, batch_size=500):
    _, _, x, y, mean = data
    model.eval()
    loss, correct = 0., 0
    for start in range(0, len(y), batch_size):
        xx, yy = x[start:start+batch_size].float() - mean, y[start:start+batch_size]
        logits = model(xx)
        loss += F.cross_entropy(logits, yy, reduction='sum').item()
        correct += (logits.argmax(1) == yy).sum().item()
    model.train()
    return loss / len(y), 100 * correct / len(y)


def run(root, name, seed, data, batch_size=1000, eval_every=500, device='cuda', smoke_steps=None):
    cfg = dict(EXPERIMENTS[name])
    if smoke_steps is not None:
        cfg['steps'] = smoke_steps
        eval_every = max(1, smoke_steps // 2)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device == 'cuda': torch.cuda.manual_seed_all(seed)
    model = ResNet56(cfg['bn_momentum']).to(device)
    optimizer = CaffeSGD(model)
    tag = f'{name}_seed{seed}' + ('_smoke' if smoke_steps else '')
    out = Path(root) / 'results'; (out / 'checkpoints').mkdir(parents=True, exist_ok=True)
    ckpt = out / 'checkpoints' / f'{tag}.pt'
    meta_path = out / f'{tag}.json'
    signature = dict(config=cfg, batch_size=batch_size, seed=seed, version=1)
    rows, elapsed, start_step, pointer, order = [], 0., 0, 0, None
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=device, weights_only=False)
        if saved['signature'] != signature:
            raise ValueError(f'{tag}: changed configuration; use a new results folder')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        rows, elapsed, start_step = saved['rows'], saved['elapsed'], saved['step']
        pointer, order = saved['pointer'], saved['order']
        torch.set_rng_state(saved['cpu_rng'].cpu())
        if device == 'cuda': torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
        if start_step >= cfg['steps']:
            print(f'{tag}: already finished', flush=True)
            return rows
        print(f'{tag}: resume at {start_step}', flush=True)
    train_x, train_y, _, _, mean = data
    def sync():
        if device == 'cuda': torch.cuda.synchronize()
    sync(); clock = time.perf_counter()
    losses, correct, count = 0., 0, 0
    model.train()
    for step in range(start_step, cfg['steps']):
        if order is None or pointer + batch_size > len(train_y):
            order = torch.randperm(len(train_y), device=device); pointer = 0
        ids = order[pointer:pointer+batch_size]; pointer += batch_size
        x, y = train_x[ids].float() - mean, train_y[ids]
        mirror = torch.rand((len(y), 1, 1, 1), device=device) < 0.5
        x = torch.where(mirror, x.flip(-1), x)
        lr = float(learning_rate(step, cfg))
        for group in optimizer.param_groups: group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        logits = model(x); loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f'{tag}: nonfinite loss at step {step}, LR={lr}; no silent fallback')
        loss.backward(); optimizer.step()
        losses += loss.detach(); correct += (logits.detach().argmax(1) == y).sum(); count += len(y)
        done = step + 1
        if done % eval_every == 0 or done == cfg['steps']:
            sync(); elapsed += time.perf_counter() - clock
            test_loss, test_accuracy = evaluate(model, data)
            row = dict(step=done, train_seconds=elapsed, lr=lr, train_loss=float(losses)/ (count / batch_size),
                       train_accuracy=100*float(correct)/count, test_loss=test_loss, test_accuracy=test_accuracy)
            rows.append(row)
            with open(out / f'{tag}.csv', 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(row)); writer.writeheader(); writer.writerows(rows)
            saved = dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         rows=rows, elapsed=elapsed, step=done, pointer=pointer, order=order,
                         cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if device=='cuda' else None)
            temp = ckpt.with_suffix('.tmp'); torch.save(saved, temp); temp.replace(ckpt)
            meta_path.write_text(json.dumps(signature, indent=2))
            remaining = elapsed / done * (cfg['steps'] - done) / 3600
            print(f'{tag}: {done}/{cfg["steps"]}, test {test_accuracy:.2f}%, loss {row["train_loss"]:.3f}, remaining ~{remaining:.2f} h', flush=True)
            losses, correct, count = 0., 0, 0
            sync(); clock = time.perf_counter()
    return rows


def summarize(root):
    out = Path(root) / 'results'; figdir = out / 'figures'; figdir.mkdir(exist_ok=True)
    runs = {}
    for p in sorted(out.glob('*_seed*.csv')):
        if '_smoke' in p.stem: continue
        with open(p) as f: runs[p.stem] = [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    if not runs: return
    table = []
    for tag, rows in runs.items():
        threshold = next((r for r in rows if r['test_accuracy'] >= 90), None)
        at10k = next((r for r in rows if r['step'] == 10000), None)
        table.append(dict(run=tag, steps=int(rows[-1]['step']), final_accuracy=rows[-1]['test_accuracy'],
                          accuracy_at_10000=at10k['test_accuracy'] if at10k else '',
                          steps_to_90=int(threshold['step']) if threshold else '',
                          seconds_to_90=threshold['train_seconds'] if threshold else '',
                          train_seconds=rows[-1]['train_seconds']))
    with open(out / 'summary.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    for x, filename in [('step','accuracy_steps.png'),('train_seconds','accuracy_time.png')]:
        fig, axes = plt.subplots(1,2,figsize=(12,4))
        for tag, rows in runs.items():
            for ax in axes: ax.plot([r[x] for r in rows],[r['test_accuracy'] for r in rows],label=tag)
        axes[0].set_title('Full training'); axes[1].set_title('First 10,000 updates')
        axes[1].set_xlim(0,10000 if x=='step' else max(r['train_seconds'] for rr in runs.values() for r in rr if r['step']<=10000))
        for ax in axes:
            ax.set(xlabel='Optimizer updates' if x=='step' else 'Training time, seconds',ylabel='Test accuracy, %')
            ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(figdir/filename,dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for name,cfg in EXPERIMENTS.items():
        steps=np.linspace(0,cfg['steps']-1,1000,dtype=int)
        ax.plot(steps+1,[learning_rate(int(s),cfg) for s in steps],label=name)
    ax.set(xlabel='Optimizer updates',ylabel='Learning rate'); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(figdir/'lr_schedules.png',dpi=160); plt.close(fig)
    print(json.dumps(table,indent=2))


def main(root='.', seeds=(0,), names=('super','low_lr','baseline')):
    root=Path(root)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required for full experiments')
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    out=root/'results'; out.mkdir(exist_ok=True)
    env=dict(torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(0), precision='FP32, TF32 disabled',
             batch_size=1000, local_batchnorm=1000, seeds=list(seeds))
    (out/'environment.json').write_text(json.dumps(env,indent=2))
    data=read_data(root,'cuda'); print(env,flush=True)
    # A fixed low-LR timing check does not change experiment weights.
    run(root,'baseline',999,data,eval_every=100,smoke_steps=200)
    smoke=out/'baseline_seed999_smoke.csv'
    with open(smoke) as f: timing=list(csv.DictReader(f))
    seconds=float(timing[-1]['train_seconds'])/200
    print(f'Estimated training only: {100000*len(seeds)*seconds/3600:.2f} hours for all runs; evaluation/checkpoints add time.',flush=True)
    for seed in seeds:
        for name in names: run(root,name,seed,data)
    summarize(root)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--root',default='.')
    parser.add_argument('--seeds',type=int,nargs='+',default=[0])
    parser.add_argument('--experiments',nargs='+',choices=list(EXPERIMENTS),default=['super','low_lr','baseline'])
    args=parser.parse_args(); main(args.root,args.seeds,args.experiments)
