import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from nuScenes.manydepth.layers import disp_to_depth
AXES = ((0, 1), (1, 0), (1, 1), (1, -1))

def stack(z):
    (h, w) = z.shape[-2:]

    def view(y, x):
        return z[..., 1 + y:h - 1 + y, 1 + x:w - 1 + x]
    return torch.cat([view(0, 0)] + [(view(y, x) + view(-y, -x)) / 2 for (y, x) in AXES], 1)

def bend(z):
    v = stack(z)
    (a, b) = (v[:, :1], v[:, 1:])
    return (a - b) / (a + b)

class GeometryAwareRepresentationHead(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.decode = nn.Sequential(nn.Conv2d(3 * width, width, 1), nn.ReLU(), nn.Conv2d(width, 1, 1))

    def one(self, q, dy, dx):
        (h, w) = q.shape[-2:]
        c = q[..., 1:-1, 1:-1]
        p = q[..., 1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        n = q[..., 1 - dy:h - 1 - dy, 1 - dx:w - 1 - dx]
        return self.decode(torch.cat((c, (p + n) / 2, (p - n).abs()), 1))

    def forward(self, q):
        f = self.one
        if torch.is_grad_enabled():

            def f(z, y, x):
                return checkpoint(self.one, z, y, x, use_reentrant=False, preserve_rng_state=False)
        return torch.cat([f(q, y, x) for (y, x) in AXES], 1)

@torch.no_grad()
def midrank(x):
    flat = x.flatten(1).contiguous()
    values = flat.sort(dim=1).values
    left = torch.searchsorted(values, flat)
    right = torch.searchsorted(values, flat, right=True)
    return ((left + right).to(x.dtype) / (2 * flat.size(1))).view_as(x)

def supervision(logits, order):
    return (logits.sigmoid() - order).square().mean()

def install(t):
    assert list(t.matching_ids) == [0, -1] and 3 in t.opt.scales
    enc = t.models['encoder']
    width = int(enc.num_ch_enc[2])
    with torch.random.fork_rng(devices=[]):
        head = GeometryAwareRepresentationHead(width)
    t.garl_head = head.to(t.device)
    group = t.model_optimizer.param_groups[0]
    t.model_optimizer.add_param_group({'params': list(head.parameters()), 'lr': group['lr'], 'initial_lr': group['initial_lr']})
    t.model_lr_scheduler.base_lrs.append(group['initial_lr'])
    native = t.compute_TS_losses

    def measure(x):
        return bend(disp_to_depth(x['disp', 3], t.opt.min_depth, t.opt.max_depth)[0])

    def attach(out, ref, day, *args, **kw):
        orig = native(out, ref, day, *args, **kw)
        a = measure(ref).detach()
        b = measure(day).detach()
        q = enc.features[2]
        assert q.size(1) == width
        z = head(q)
        assert z.shape == a.shape == b.shape
        order = midrank((a - b).abs())
        penalty = supervision(z, order)
        return {**orig, 'garl_loss': penalty, 'loss': orig['loss'] + penalty}
    t.compute_TS_losses = attach
    return head
