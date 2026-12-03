"""Parameter-matched route profiles; frozen acoustic state, no runtime activation."""
import math
import torch
from torch.nn import functional as F
from config_v3 import C, BINS, DT, FRAMES
from frontend_v3 import FINE_BINS
from model_v3 import AmbientNet

PROFILES = ("S_SHARED", "P_QUERY_INDEPENDENT")
PARAMETERS = (91572, 4664, 86908)


class RouteCausalityNet(AmbientNet):
    def __init__(self, profile):
        if profile not in PROFILES:
            raise ValueError("ROUTE_PROFILE")
        super().__init__("N5")
        self.profile = profile
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith("routes."))
        self.train(False)
        if self.parameter_counts() != PARAMETERS:
            raise ValueError("ROUTE_PARAMETER_COUNTS")

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        trained = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trained, total-trained

    def train(self, mode=True):
        super().train(False)
        self.training = mode
        self.routes.train(mode)
        return self

    def reset_routes(self, seed):
        if type(seed) is not int:
            raise ValueError("ROUTE_SEED")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            values = torch.empty(48, 88, dtype=torch.float32)
            values.uniform_(-1/math.sqrt(88), 1/math.sqrt(88), generator=generator)
            self.routes[0].weight.copy_(values)
            self.routes[0].bias.zero_()
            self.routes[2].weight.zero_()
            self.routes[2].bias.zero_()

    @torch.no_grad()
    def acoustic(self, batch, h=None):
        enc = self.encode(batch)
        n, steps, _ = enc.shape
        if h is None:
            h = self.initial(n, enc.device)
        valid = batch["valid"]
        tau = .05 + F.softplus(self.tau_raw)
        alpha = 1-torch.exp(torch.as_tensor(DT, device=enc.device)/-tau)
        states = []
        for i in range(steps):
            candidate = self.cell(enc[:, i], h)
            updated = h + alpha*(candidate-h)
            h = torch.where(valid[:, i, None].bool(), updated, h*math.exp(-DT/30))
            states.append(h)
        history = torch.stack(states, dim=1)
        presence = torch.sigmoid(self.presence(torch.cat((enc, history), dim=-1)))
        masks = self.mask(enc).reshape(n, steps, C+1, BINS).softmax(dim=2)
        future = self.future(history)
        return enc, history, presence, masks, future, h

    def route(self, enc, history, presence, query, valid):
        first, last = self.routes[0], self.routes[2]
        z = torch.cat((enc, history, presence.detach()), dim=-1)
        u = F.linear(z, first.weight[:, :84], first.bias)
        v = F.linear(query, first.weight[:, 84:], None)
        active_h = F.silu(u+v)
        passive_h = active_h if self.profile == "S_SHARED" else F.silu(u)
        active = torch.sigmoid(F.linear(active_h, last.weight[:C], last.bias[:C]))
        passive = torch.sigmoid(F.linear(passive_h, last.weight[C:], last.bias[C:]))
        # Same gate order as the original: detached raw presence, valid, then query.
        active = active*presence.detach()*valid[..., None]*query
        passive = passive*presence.detach()*valid[..., None]
        return active, passive

    def forward(self, batch, h=None):
        enc, history, presence, masks, future, h = self.acoustic(batch, h)
        active, passive = self.route(enc, history, presence, batch["query"], batch["valid"])
        return dict(presence=presence*batch["valid"][..., None], active=active,
                    passive=passive, masks=masks, future=future), h


def parity_fixture(device="cpu"):
    """One synthetic 8-window input; never sampled from train/dev."""
    steps = 8
    x = torch.linspace(-1., 1., steps*BINS).reshape(1, steps, BINS)
    fine = torch.linspace(-2., 2., steps*FINE_BINS).reshape(1, steps, FINE_BINS)
    query = torch.zeros(1, steps, C)
    for i in range(steps):
        if i % 3:
            query[0, i, i % C] = 1
    valid = torch.ones(1, steps)
    valid[0, 4] = 0
    fine_valid = torch.ones(1, steps)
    fine_valid[0, :2] = 0
    values = dict(x=x, short=x[:, :, None, :].repeat(1, 1, FRAMES, 1),
                  fine=fine, fine_valid=fine_valid, query=query, valid=valid)
    return {k: v.to(device) for k, v in values.items()}
