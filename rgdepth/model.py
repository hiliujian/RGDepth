import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
EXTRA_ORIGINS = ('band', 'proper')
MODES = ('ordinary', *EXTRA_ORIGINS)
PARTS = ('encoder', 'depth', 'pose_encoder', 'pose')

def read_weights(directory):
    return {part: torch.load(Path(directory) / (part + '.pth'), map_location='cpu', weights_only=True) for part in PARTS}

def state_hash(state):
    h = hashlib.sha256()
    for part in PARTS:
        for (k, v) in sorted(state[part].items()):
            if torch.is_tensor(v):
                h.update((part + '/' + k + str((v.shape, v.dtype))).encode())
                h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def precision():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

def tent(a, d):
    t = F.pad(a, (d, d, 0, 0), mode='replicate')
    a = (2 * a + t[..., :-2 * d] + t[..., 2 * d:]) / 4
    t = F.pad(a, (0, 0, d, d), mode='replicate')
    return (2 * a + t[..., :-2 * d, :] + t[..., 2 * d:, :]) / 4

def lowpass(q):
    for d in (1, 2, 4):
        q = tent(q, d)
    return q

def signed(a, b):
    z = []
    for _ in range(3):
        aa = F.avg_pool2d(a, 2, 2)
        bb = F.avg_pool2d(b, 2, 2)
        c = a - F.interpolate(aa, scale_factor=2, mode='nearest')
        d = b - F.interpolate(bb, scale_factor=2, mode='nearest')
        z.append(torch.zeros_like(c).clamp(torch.minimum(c, d), torch.maximum(c, d)))
        (a, b) = (aa, bb)
    q = (a + b) * 0.5
    for c in reversed(z):
        q = c + F.interpolate(q, scale_factor=2, mode='nearest')
    return q

def projection(left, right, support, base, alpha, method):
    degree = 2 * torch.minimum(alpha, 1 - alpha)
    if method == 'band':
        (a, b) = (torch.where(support, t, base) for t in (left, right))
        out = signed(a, b)
        return torch.where(support & (out > 0), base + degree * (out - base), base)
    if method != 'proper':
        raise ValueError(method)
    pair = torch.cat([torch.where(support, t, base) for t in (left, right)], 1)
    centre = pair.mean(1, True)
    levels = pair.log()

    def safe(n, d):
        return n / torch.where(d > 0, d, torch.ones_like(d))
    mu = lowpass(pair)
    second = lowpass(pair.square())
    variance = (second - mu.square()).clamp_min(0)
    confidence = safe(variance, variance + (pair - mu).square())
    gate = confidence.prod(1, keepdim=True)
    avg_log = lowpass(levels)
    smooth = avg_log.exp().mean(1, True)
    wide = tent(avg_log, 8).exp().mean(1, True)
    m2 = lowpass(levels.square())
    xy = lowpass(levels[:, :1] * levels[:, 1:])
    total = (m2 - avg_log.square()).clamp_min(0).mean(1, True)
    common = (xy - avg_log[:, :1] * avg_log[:, 1:]).clamp_min(0)
    noise = (total - common).clamp_min(0)
    guide = safe(noise, noise + common)
    smooth = smooth + guide * (wide - smooth)
    out = centre + gate * (smooth - centre)
    return torch.where(support & (out > 0), base + degree * (out - base), base)

def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as fd:
        for line in iter(lambda : fd.read(2 ** 20), b''):
            h.update(line)
    return h.hexdigest()

def cameras(K, height, width):
    out = []
    for mirror in (False, True):
        for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            p = K[:1].clone()
            if mirror:
                p[:, 0, 2] = width // 4 - 1 - p[:, 0, 2]
            p[:, 0, 2] -= dx / 2
            p[:, 1, 2] -= dy / 2
            out.extend((p, p.inverse() if mirror or dx or dy else K[1:2]))
    return torch.cat(out)

def normalize_matrix(k, original_size, target_size):
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.asarray(k, dtype=np.float64)
    assert mat[0, 0] > 0 and mat[1, 1] > 0 and np.isfinite(mat).all()
    mat[0] /= original_size[0]
    mat[0] *= target_size[1] // 4
    mat[1] /= original_size[1]
    mat[1] *= target_size[0] // 4
    return torch.tensor(np.stack([mat, np.linalg.pinv(mat)]), dtype=torch.float32)

def input_tensor(path, shape):
    with Image.open(path) as img:
        size = img.size
        rgb = img.convert('RGB').resize((shape[1], shape[0]), Image.Resampling.LANCZOS)
        arr = np.asarray(rgb).copy()
    return ((torch.from_numpy(arr).permute(2, 0, 1).contiguous().float() / 255.0)[None], size)

def cost(a, b, grid):
    return torch.cat([(F.grid_sample(b.expand(v.shape[0], -1, -1, -1), v, align_corners=True) - a).abs().mean(1) for v in grid.split(8)])

class Student:

    def __init__(self, state, device, multi, four, shape=(320, 576), sampler=cost, mode='proper'):
        if mode not in MODES or four != (mode in EXTRA_ORIGINS):
            raise ValueError(mode)
        self.mode = mode
        from nuScenes.manydepth import networks as n
        from nuScenes.manydepth.layers import disp_to_depth, transformation_from_parameters
        from nuScenes.manydepth.utils import post_process_inv_depth, inv2depth
        self.disp = disp_to_depth
        self.pose_matrix = transformation_from_parameters
        self.blend = post_process_inv_depth
        self.inverse = inv2depth
        self.shape = shape
        self.multi = multi
        self.four = four
        self.sampler = sampler
        (H, W) = shape
        assert H % 32 == 0 and W % 32 == 0
        self.enc = n.ResnetEncoderMatching(18, False, H, W, 3.5, 80.0, 128, True, 'sid', normalizing_mode='Daytime')
        self.decode = n.DepthDecoder(self.enc.num_ch_enc, [0, 1, 2, 3])
        self.pe = n.ResnetEncoder(18, False, num_input_images=2, normalizing_mode='Daytime')
        self.pose = n.PoseDecoder(self.pe.num_ch_enc, num_input_features=1, num_frames_to_predict_for=2)
        self.nets = {'encoder': self.enc, 'depth': self.decode, 'pose_encoder': self.pe, 'pose': self.pose}
        for (part, net) in self.nets.items():
            source = {k: v for (k, v) in state[part].items() if torch.is_tensor(v)}
            if part == 'encoder' and shape != (320, 576):
                for (name, parameter) in net.named_parameters():
                    if name.startswith('backprojector.') and (not parameter.requires_grad):
                        source[name] = parameter.detach()
            net.load_state_dict(source, strict=True)
            net.eval()
            if device == 'cuda':
                net.cuda()
            else:
                assert device == 'cpu'
        self.enc.compute_depth_bins(3.5, 80.0)
        self.limits = torch.tensor([W // 4 - 1.0, H // 4 - 1.0], device=device)
        self.edges = self.limits - 1.0
        self.origins = [(0, 0), (0, 1), (1, 0), (1, 1)] if four else [(0, 0)]

    def volume(self, a, b, rt, k, i):
        if self.multi and i >= 8 and (self.mode != 'ordinary'):
            rt = rt.clone()
            rt[..., 0, 1:] *= -1
            rt[..., 1:, 0] *= -1
        world = self.enc.backprojector(self.enc.warp_depths, k[i + 1:i + 2])
        grid = self.enc.projector(world, k[i:i + 1], rt)
        uv = (grid / 2 + 0.5) * self.limits
        ok = ((uv >= 2) & (uv <= self.edges)).all(-1)
        valid = torch.zeros_like(ok)
        valid[:, 2:-2, 2:-2] = ok[:, 2:-2, 2:-2]
        error = self.sampler(a, b, grid) * valid
        volume = (error / ((error > 0).float() + 1e-07))[None]
        miss = (volume == 0).float()
        filled = volume * (1.0 - miss) + volume.max(1, True)[0] * miss
        return filled * self.enc.compute_confidence_mask(filled * (1.0 - miss))[:, None]

    def __call__(self, x, previous, k, night):
        assert tuple(x.shape) == (1, 3, *self.shape)
        if self.multi:
            assert previous is not None and previous.shape == x.shape
        else:
            previous = x
        labels = ['night' if night else 'day']
        (angles, trans) = self.pose([self.pe(torch.cat((previous, x), 1), labels)])
        with torch.device(x.device):
            rt = self.pose_matrix(angles[:, 0], trans[:, 0], invert=True)

        def stem(t):
            return self.enc.layer0((t - 0.1652) / 0.1728 if night else (t - 0.413) / 0.2093)

        def orient(now, prev, index):
            base = stem(now)
            reference = stem(prev) if self.multi else base
            invs = []
            masks = []
            for (z, (y, u)) in enumerate(self.origins):
                if self.four and z not in ((1, 2) if index else (0, 3)):
                    continue

                def phase(t):
                    return F.pad(t[..., y:, u:], (0, u, 0, y)) if z else t
                a = phase(base)
                b = self.enc.layer1(a)
                pair = self.enc.layer1(phase(reference)) if self.multi else b
                cv = self.volume(b, pair, rt, k, index + z * 2)
                t = self.enc.reduce_conv(torch.cat((b, cv), 1))
                features = [a, b]
                for module in (self.enc.layer2, self.enc.layer3, self.enc.layer4):
                    t = module(t)
                    features.append(t)
                zeta = self.disp(self.decode(features)['disp', 0], 0.1, 80.0)[0]
                if not self.four:
                    return [zeta]
                kept = zeta[..., :self.shape[0] - 2 * y, :self.shape[1] - 2 * u]
                invs.append(F.pad(kept, (2 * u, 0, 2 * y, 0)) if z else zeta)
                masks.append(F.pad(torch.ones_like(kept), (2 * u, 0, 2 * y, 0)))
            visible = sum(masks)
            out = sum(invs) / visible.clamp_min(1)
            if index:
                out = torch.where(visible > 0, out, F.pad(out[:, :, 2:, 2:], (2, 0, 2, 0), mode='replicate'))
            return [out, visible]
        a = orient(x, previous, 0)
        b = orient(x.flip(-1), previous.flip(-1), 8)
        (left, right) = (a[0], b[0])
        q = self.blend(left, right, method='mean')
        if self.four:
            z = self.blend(torch.ones_like(left), torch.zeros_like(right), method='mean')
            q = projection(left, right.flip(-1), a[1] * b[1].flip(-1) == 4, q, z, self.mode)
        depths = [self.inverse(q)]
        return torch.cat(depths if self.multi else [z.log().exp() for z in depths], 1)
