import torch

def corrections(native, registered, mode='coherence'):
    if mode != 'coherence':
        raise ValueError(mode)
    changes = registered.log() - native.log()
    (a, b) = changes.chunk(2, 1)
    energy = a.square() + b.square()
    support = (2 * a * b / torch.where(energy > 0, energy, 1.0)).clamp_min(0.0)
    change = changes.mean(1, True)
    centered = native.log() - native.log().mean((2, 3), True)
    support = support * torch.sigmoid(-change.sign() * centered).prod(1, True)
    ordered = changes.flatten(-2).sort(dim=-1).values
    shift = ordered[..., (ordered.shape[-1] - 1) // 2, None, None]
    target = registered * (-shift).exp()
    (x, y) = target.log().chunk(2, 1)
    gap = (x - y).abs() / 2
    mag = change.abs()

    def share(other):
        total = mag + other
        return torch.where(total > 0, mag / torch.where(total > 0, total, 1.0), 0.5)
    conf = support * (share(mag.mean((2, 3), True)) * share(gap))
    norm = conf.mean((2, 3), True)
    return (target, torch.where(norm > 0, conf / torch.where(norm > 0, norm, 1.0), torch.ones_like(conf)))

def match(q, target, confidence):
    return ((q - target).abs() / (q + target) * confidence).mean()

class Frozen:

    def __init__(self, student, paired):
        self.student = student
        self.paired = paired

    def __call__(self, x, y, k, night):
        captured = []
        central = []

        def remember(module, inputs):
            captured.append(inputs[0])
        hook = self.student.decode.register_forward_pre_hook(remember)

        def capture_disp(module, inputs, result):
            if not central:
                central.append(self.student.disp(result['disp', 0], 0.1, 80.0)[0])
        tap = self.student.decode.register_forward_hook(capture_disp)
        self.student.multi = self.paired
        try:
            label = self.student(x, y, k, night).reciprocal()
        finally:
            hook.remove()
            tap.remove()
        if len(captured) != (4 if self.student.four else 2):
            raise RuntimeError('Unexpected number of decoded maps.')
        return (*captured[0], central[0], label)

def reflect_one(x):
    cols = torch.cat((x[..., 1:2], x, x[..., -2:-1]), dim=-1)
    return torch.cat((cols[..., 1:2, :], cols, cols[..., -2:-1, :]), dim=-2)

def deterministic_backward(net):
    for layer in net.modules():
        if isinstance(layer, torch.nn.ReflectionPad2d):
            if tuple(layer.padding) != (1, 1, 1, 1):
                raise ValueError('Only the upstream one-pixel reflection is supported.')
            layer.forward = reflect_one
    torch.use_deterministic_algorithms(True)
