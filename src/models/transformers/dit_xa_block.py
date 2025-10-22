from functools import partial

from torch import nn

from kappamodules.init import init_norms_as_noaffine
from kappamodules.layers import DropPath
from src.models.layers.mlp import Mlp
from src.models.transformers.dit_conditioning import Dit
from src.models.transformers.xa import CrossAttention

def modulate_scale_shift(x, scale, shift):
    # if x.ndim == 3:
    #     scale = scale.unsqueeze(1)
    #     shift = shift.unsqueeze(1)
    return x * (1 + scale) + shift


def modulate_gate(x, gate):
    # if x.ndim == 3:
    #     gate = gate.unsqueeze(1)
    return gate * x


class DitXABlock(nn.Module):
    """ adaptive norm block (https://github.com/facebookresearch/DiT) """

    def __init__(
            self,
            dim,
            num_heads,
            mlp_hidden_dim=None,
            cond_dim=None,
            qkv_bias=True,
            drop_path=0.,
            attn_ctor=None,
            xattn_ctor=CrossAttention,
            eps=1e-6,
            init_weights="xavier_uniform",
            init_norms="nonaffine",
            init_last_proj_zero=False,
            init_modulation_zero=False,
            init_gate_zero=False,
    ):
        super().__init__()
        # DiT uses non-affine LayerNorm and GELU with tanh-approximation
        norm_ctor = partial(nn.LayerNorm, elementwise_affine=False)
        act_ctor = partial(nn.GELU, approximate="tanh")
        # properties
        self.init_norms = init_norms
        mlp_hidden_dim = mlp_hidden_dim or dim * 4
        cond_dim = cond_dim or dim
        # modulation
        self.modulation = Dit(
            cond_dim=cond_dim,
            out_dim=dim,
            init_weights="zero" if init_modulation_zero else init_weights,
            num_outputs=9,
            gate_indices=[2, 5, 8],
            init_gate_zero=init_gate_zero,
        )
        # attn
        self.norm1 = norm_ctor(dim, eps=eps)
        self.attn = attn_ctor(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            init_weights=init_weights,
            init_last_proj_zero=init_last_proj_zero,
        )
        self.drop_path1 = DropPath(drop_prob=drop_path)
        # xattn
        self.norm3 = norm_ctor(dim, eps=eps)
        self.xattn = xattn_ctor(
            dim=dim,
            num_heads=num_heads,
            init_weights=init_weights,
            init_last_proj_zero=init_last_proj_zero,
        )
        self.drop_path3 = DropPath(drop_prob=drop_path)
        # mlp
        self.norm2 = norm_ctor(dim, eps=eps)
        self.mlp = Mlp(
            in_dim=dim,
            hidden_dim=mlp_hidden_dim,
            act_ctor=act_ctor,
            init_weights=init_weights,
            init_last_proj_zero=init_last_proj_zero,
        )
        self.drop_path2 = DropPath(drop_prob=drop_path)
        #
        self.reset_parameters()

    def reset_parameters(self):
        if self.init_norms == "torch":
            pass
        elif self.init_norms == "nonaffine":
            init_norms_as_noaffine(self.norm1)
            init_norms_as_noaffine(self.norm2)
        else:
            raise NotImplementedError

    def _attn_residual_path(self, x, scale, shift, gate, **kwargs):
        x = modulate_scale_shift(self.norm1(x), scale=scale, shift=shift)
        x = self.attn(x, **kwargs)
        return modulate_gate(x, gate=gate)

    def _mlp_residual_path(self, x, scale, shift, gate):
        return modulate_gate(self.mlp(modulate_scale_shift(self.norm2(x), scale=scale, shift=shift)), gate=gate)

    def _xattn_residual_path(self, x, kv, scale, shift, gate, **kwargs):
        x = modulate_scale_shift(self.norm3(x), scale=scale, shift=shift)
        x = self.xattn(x, kv=kv, **kwargs)
        return modulate_gate(x, gate=gate)

    def forward(self, x, cond, **kwargs):
        scale1, shift1, gate1, scale2, shift2, gate2, scale3, shift3, gate3 = self.modulation(cond)
        x = self.drop_path3(
            x,
            residual_path=self._xattn_residual_path,
            residual_path_kwargs=dict(
                scale=scale3,
                shift=shift3,
                gate=gate3,
                **kwargs,
            ),
        )
        x = self.drop_path1(
            x,
            residual_path=self._attn_residual_path,
            residual_path_kwargs=dict(
                scale=scale1,
                shift=shift1,
                gate=gate1,
                **kwargs,
            ),
        )
        x = self.drop_path2(
            x,
            residual_path=self._mlp_residual_path,
            residual_path_kwargs=dict(
                scale=scale2,
                shift=shift2,
                gate=gate2,
            ),
        )
        return x
