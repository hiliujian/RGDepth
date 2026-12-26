import torch
from torch.utils.checkpoint import checkpoint

def histogram(t, img, num_bins, min_depth, max_depth):
    (n, _, h, w) = img.shape
    length = (max_depth - min_depth) / (num_bins - 1)
    width = length / 2
    centers = torch.linspace(min_depth, max_depth, num_bins).to(t.device)
    flat = img.view(n * h * w)
    hist = torch.zeros(num_bins, device=img.device)

    def mass(x, center):
        upper = torch.sigmoid((x - (center - length / 2)) / width)
        lower = torch.sigmoid((x - (center + length / 2)) / width)
        return torch.sum(upper - lower)
    for (i, center) in enumerate(centers):
        hist[i] += checkpoint(mass, flat, center, use_reentrant=False, preserve_rng_state=False)
    hist = (hist + 1e-07) / (n * h * w)
    return hist / torch.sum(hist)

def recompute_per_image(native):

    def run(current_feats, lookup_feats, relative_poses, K, invK):
        args = (current_feats, lookup_feats, relative_poses, K.clone(), invK.clone())
        if not torch.is_grad_enabled() or not any((a.requires_grad for a in args)):
            return native(*args)
        outputs = [checkpoint(native, *(v[i:i + 1] for v in args), use_reentrant=False, preserve_rng_state=False) for i in range(current_feats.shape[0])]
        return tuple((torch.cat(items, 0) for items in zip(*outputs)))
    return run

def install(t):
    from types import MethodType
    t.differentiable_histogram = MethodType(histogram, t)
    student = t.models['encoder']
    for name in ['match_features', 'match_features_dotproduct_high_level']:
        setattr(student, name, recompute_per_image(getattr(student, name)))
