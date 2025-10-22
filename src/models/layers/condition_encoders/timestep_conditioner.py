from kappamodules.functional.pos_embed import get_sincos_1d_from_seqlen
from torch import nn

from src.models.layers.mlp import Mlp
from src.models.posenc.positional_embeddings import ContinuousSincosEmbed


class TimestepConditioner(nn.Module):
    def __init__(
        self,
        dim,
        timestep_mlp_hidden,
        condition_dim,
        init_weights="torch",
        max_range=1000,
    ):
        super().__init__()
        self.max_range = max_range
        self.dim = dim
        self.condition_dim = condition_dim
        # buffer/modules
        self.posenc = ContinuousSincosEmbed(dim=timestep_mlp_hidden, ndim=dim)
        self.timestep_mlp = Mlp(
            in_dim=timestep_mlp_hidden,
            out_dim=condition_dim,
            hidden_dim=timestep_mlp_hidden,
            init_weights=init_weights,
        )

    def forward(self, timestep):
        # posenc
        enc = self.posenc(timestep * self.max_range)
        # embed
        timestep_embed = self.timestep_mlp(enc)
        return timestep_embed
