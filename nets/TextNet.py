import torch
from torch import nn
from torch.nn import functional as F



class TextNet(nn.Module):
    def __init__(self, in_dim, bit, h_layers=2, mid=4096, p_drop=0.2, norm=True):
        super().__init__()
        layers, dim = [], in_dim
        for i in range(h_layers - 1):
            layers += [nn.Linear(dim, mid, bias=False),
                       nn.LayerNorm(mid), nn.GELU(), nn.Dropout(p_drop)]
            dim = mid
        layers += [nn.Linear(dim, bit)]
        self.enc = nn.Sequential(*layers)
        self.shortcut = nn.Linear(in_dim, bit, bias=False) if in_dim != bit else nn.Identity()

        dec_layers = [nn.Linear(bit, mid), nn.GELU(), nn.Dropout(p_drop)]
        if h_layers > 2:
            for _ in range(h_layers - 2):
                dec_layers += [nn.Linear(mid, mid), nn.GELU(), nn.Dropout(p_drop)]
        dec_layers += [nn.Linear(mid, in_dim)]
        self.dec = nn.Sequential(*dec_layers)

        self.norm = norm

    def forward(self, x):
        h    = self.enc(x) + self.shortcut(x)
        code = torch.tanh(h)
        if self.norm:
            code = F.normalize(code, dim=1)
        recon = self.dec(code)
        return code, recon


