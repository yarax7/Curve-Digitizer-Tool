"""U-Net for curve pixels: one channel says "this pixel is part of a data curve", EMB channels give
each pixel an embedding in which pixels of the same curve lie close together and different curves
lie far apart (discriminative loss, De Brabandere et al. 2017). Trained from scratch, 3.7 M
parameters: no pretrained download, so it also works on an offline computer."""
import torch
import torch.nn as nn
import torch.nn.functional as F

EMB = 8


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.ReLU(inplace=True))


class CurveNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 192, 256), emb=EMB):
        super().__init__()
        self.downs = nn.ModuleList()
        cin = 3
        for w in widths:
            self.downs.append(_block(cin, w))
            cin = w
        self.ups = nn.ModuleList()
        for w_skip, w in zip(reversed(widths[:-1]), reversed(widths[1:])):
            self.ups.append(_block(w + w_skip, w_skip))
        self.head = nn.Conv2d(widths[0], 1 + emb, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.downs):
            x = d(x)
            if i < len(self.downs) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for u in self.ups:
            s = skips.pop()
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = u(torch.cat([x, s], 1))
        out = self.head(x)
        return out[:, :1], out[:, 1:]              # mask logit, embedding


def normalize(img_uint8):
    """HxWx3 uint8 -> 1x3xHxW float tensor in [-1, 1]."""
    t = torch.from_numpy(img_uint8).permute(2, 0, 1).float() / 127.5 - 1.0
    return t.unsqueeze(0)


def discriminative_loss(emb, inst, delta_v=0.5, delta_d=1.5):
    """emb: B x E x H x W, inst: B x H x W (0 background, 1..254 curves, 255 ignore)."""
    total, n = emb.new_zeros(()), 0
    for b in range(emb.shape[0]):
        ids = [int(i) for i in torch.unique(inst[b]) if 0 < int(i) < 255]
        if not ids:
            continue
        e = emb[b].flatten(1)                     # E x HW
        lab = inst[b].flatten()
        means, l_var = [], emb.new_zeros(())
        for i in ids:
            v = e[:, lab == i]
            mu = v.mean(1, keepdim=True)
            means.append(mu)
            l_var = l_var + (F.relu((v - mu).norm(dim=0) - delta_v) ** 2).mean()
        l_var = l_var / len(ids)
        M = torch.cat(means, 1)                    # E x K
        l_dist = emb.new_zeros(())
        if len(ids) > 1:
            d = torch.cdist(M.t(), M.t())
            off = ~torch.eye(len(ids), dtype=torch.bool, device=emb.device)
            l_dist = (F.relu(2 * delta_d - d[off]) ** 2).mean()
        l_reg = M.norm(dim=0).mean()
        total = total + l_var + l_dist + 0.001 * l_reg
        n += 1
    return total / max(n, 1)
