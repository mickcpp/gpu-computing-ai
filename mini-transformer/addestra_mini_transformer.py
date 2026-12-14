import math
import torch
from torch import nn

torch.set_num_threads(1)
torch.manual_seed(7)

d = 2


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Parameter(torch.randn(d, d) * 0.4)
        self.k = nn.Parameter(torch.randn(d, d) * 0.4)
        self.v = nn.Parameter(torch.randn(d, d) * 0.4)

    def forward(self, x, m, causal=False):
        q = x @ self.q
        k = m @ self.k
        v = m @ self.v
        s = q @ k.transpose(-1, -2) / math.sqrt(d)
        if causal:
            s = s.masked_fill(
                torch.ones(s.shape[-2:], dtype=torch.bool).triu(1),
                float("-inf"),
            )
        a = s.softmax(-1)
        return a @ v


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.src = nn.Parameter(torch.randn(4, d) * 0.5)
        self.tgt = nn.Parameter(torch.randn(6, d) * 0.5)
        self.enc = Attention()
        self.dec = Attention()
        self.cross = Attention()
        self.out = nn.Parameter(torch.randn(d, 6) * 0.5)
        self.bias = nn.Parameter(torch.zeros(6))
        self.register_buffer("pos", torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]))

    def forward(self, x, y):
        e = self.src[x] + self.pos[: x.shape[-1]]
        h = e + self.enc(e, e)
        z = self.tgt[y] + self.pos[: y.shape[-1]]
        u = z + self.dec(z, z, True)
        r = u + self.cross(u, h)
        return r @ self.out + self.bias


x = torch.tensor([[0, 2], [0, 3], [1, 2], [1, 3]])
y = torch.tensor([[0, 2, 4], [0, 2, 5], [0, 3, 4], [0, 3, 5]])
target = torch.tensor([[2, 4, 1], [2, 5, 1], [3, 4, 1], [3, 5, 1]])

m = Model()
opt = torch.optim.Adam(m.parameters(), lr=0.025)

for i in range(2500):
    opt.zero_grad()
    p = m(x, y)
    loss = nn.functional.cross_entropy(p.flatten(0, 1), target.flatten())
    loss.backward()
    opt.step()

    if i in (0, 99, 299, 599, 999, 1499, 2499):
        print(i + 1, loss.item(), (p.argmax(-1) == target).sum().item())
    if i == 999:
        break

with torch.no_grad():
    for p in m.parameters():
        p.copy_(torch.round(p * 100) / 100)

    print(
        "rounded",
        m(x, y).argmax(-1),
        nn.functional.cross_entropy(m(x, y).flatten(0, 1), target.flatten()).item(),
    )

    for n, p in m.named_parameters():
        print(n, p.tolist())

    for a in x:
        seq = torch.tensor([[0]])
        for i in range(3):
            seq = torch.cat([seq, m(a[None, :], seq).argmax(-1)[:, -1:]], 1)
        print("greedy", a.tolist(), seq.tolist())

    torch.save(m.state_dict(), "mini_transformer_weights.pt")