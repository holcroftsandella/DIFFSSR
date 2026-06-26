import math
import torch
import torch.nn as nn
from einops import rearrange
# from basicsr.archs.arch_util import to_2tuple, trunc_normal_
from timm.models.layers import to_2tuple, trunc_normal_
from basicsr.utils.registry import ARCH_REGISTRY


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine=True, memory_efficient=False):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter('weight', None)

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        if self.weight is not None:
            output = output * self.weight
        return output

    def extra_repr(self) -> str:
        return f'dim={self.dim}, eps={self.eps}, elementwise_affine={self.elementwise_affine}'


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=1, repeats=n_rep)"""
    bs, n_kv_heads, slen, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, None, :, :]
        .expand(bs, n_kv_heads, n_rep, slen, head_dim)
        .reshape(bs, n_kv_heads * n_rep, slen, head_dim)
    )


def lambda_init_fn(depth):
    return 0.8  # - 0.6 * math.exp(-0.3 * depth)


class MultiheadDiffAttn(nn.Module):
    def __init__(
            self,
            embed_dim,
            window_size,
            num_heads,
            qkv_bias=True,
            qk_scale=None,
            attn_drop=0.,
            proj_drop=0.,
            depth=1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.window_size = window_size  # Wh, Ww
        # num_heads set to half of Transformer's #heads
        self.num_heads = num_heads // 2
        self.num_kv_heads = num_heads // 2
        self.n_rep = self.num_heads // self.num_kv_heads

        self.head_dim = embed_dim // self.num_heads // 2
        self.scaling = qk_scale or self.head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim // self.n_rep, bias=qkv_bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim // self.n_rep, bias=qkv_bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

        self.lambda_init = lambda_init_fn(depth)
        # self.lambda_init = torch.nn.Parameter(torch.tensor([0.8]), requires_grad=True)
        self.lambda_q1 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0, std=0.1))

        self.subln = RMSNorm(2 * self.head_dim, eps=1e-5, elementwise_affine=False)

    def forward(self, x, rpi, mask=None):
        bsz, tgt_len, embed_dim = x.size()
        src_len = tgt_len

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(bsz, tgt_len, 2 * self.num_heads, self.head_dim)
        k = k.view(bsz, src_len, 2 * self.num_kv_heads, self.head_dim)
        v = v.view(bsz, src_len, self.num_kv_heads, 2 * self.head_dim)

        offset = src_len - tgt_len
        q = q.transpose(1, 2)
        k = repeat_kv(k.transpose(1, 2), self.n_rep)
        v = repeat_kv(v.transpose(1, 2), self.n_rep)
        q = q * self.scaling
        attn_weights = torch.matmul(q, k.transpose(-1, -2))

        relative_position_bias = self.relative_position_bias_table[rpi.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn_weights = attn_weights + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn_weights = attn_weights.view(bsz // nw, nw, 2 * self.num_heads, tgt_len, tgt_len) + mask.unsqueeze(
                1).unsqueeze(0)
            attn_weights = attn_weights.view(-1, 2 * self.num_heads, tgt_len, tgt_len)
            attn_weights = self.softmax(attn_weights)
        else:
            attn_weights = self.softmax(attn_weights)

        lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()).type_as(q)
        lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()).type_as(q)
        lambda_full = lambda_1 - lambda_2 + self.lambda_init
        attn_weights = attn_weights.view(bsz, self.num_heads, 2, tgt_len, src_len)
        attn_weights = attn_weights[:, :, 0] - lambda_full * attn_weights[:, :, 1]

        attn = torch.matmul(attn_weights, v)
        attn = self.subln(attn)
        attn = attn * (1 - self.lambda_init)

        attn = self.attn_drop(attn)
        attn = attn.transpose(1, 2).reshape(bsz, tgt_len, self.num_heads * 2 * self.head_dim)

        attn = self.out_proj(attn)
        attn = self.proj_drop(attn)
        return attn



def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

    From: https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/layers/drop.py
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    # work with diff dim tensors, not just 2D ConvNets
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + \
        torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).

    From: https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/layers/drop.py
    """

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """
    Partition feature maps into non-overlapping windows
    Args:
        x: (B, H, W, C)
        window_size (tuple[int]): Window size (wh, ww)
    Returns:
        windows: (num_windows*B, wh, ww, C)
    """
    B, H, W, C = x.shape
    wh, ww = window_size
    x = x.view(B, H // wh, wh, W // ww, ww, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(-1, wh, ww, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Merge windows back to the complete feature map
    Args:
        windows: (num_windows*B, wh, ww, C)
        window_size (tuple[int]): Window size (wh, ww)
        H (int): Height of the feature map
        W (int): Width of the feature map
    Returns:
        x: (B, H, W, C)
    """
    wh, ww = window_size
    B = int(windows.shape[0] / (H * W / wh / ww))
    x = windows.view(B, H // wh, W // ww, wh, ww, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    x = x.view(B, H, W, -1)
    return x


class DCAL(nn.Module):
    r""" Diff Cross Attention Layer (DCAL) 

    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=7,
                 shift_size=0,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm,
				 i_layer=0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert 0 <= self.shift_size < self.window_size, 'shift_size must in 0-window_size'

        self.norm1 = norm_layer(dim)
        self.attn = MultiheadDiffAttn(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop)

        # self.scam_layer = SSCAM(dim, 3)
        # self.scam_layer = SSCAMWindow(dim, 8)

        if i_layer % 2 == 0:
            self.scam_layer = SSCAMWindow(dim, 4)
        else:
            self.scam_layer = SSCAMWindow(dim, 4, 4//2)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                       act_layer=act_layer, drop=drop)

    def forward(self, x, x_size, rpi_sa, attn_mask):
        h, w = x_size
        b, _, c = x.shape
        # assert seq_len == h * w, "input feature has wrong size"

        # if window size is larger than input resolution, we don't partition windows
        window_size, shift_size = self.window_size, self.shift_size
        if min(x_size) <= window_size:
            shift_size = 0
            window_size = min(x_size)

        shortcut = x
        x = self.norm1(x)
        x = x.view(b, h, w, c)

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-shift_size, -shift_size),
                                   dims=(1, 2))
            attn_mask = attn_mask
        else:
            shifted_x = x
            attn_mask = None

        # partition windows
        # nw*b, window_size, window_size, c
        x_windows = window_partition(shifted_x, (window_size, window_size))
        # nw*b, window_size*window_size, c
        x_windows = x_windows.view(-1, window_size * window_size, c)

        # W-MSA/SW-MSA (to be compatible for testing on images whose shapes are the multiple of window size
        attn_windows = self.attn(x_windows, rpi=rpi_sa, mask=attn_mask)

        # merge windows
        attn_windows = attn_windows.view(-1, window_size, window_size, c)
        shifted_x = window_reverse(attn_windows, (window_size, window_size),
                                   h, w)  # b h' w' c

        # reverse cyclic shift
        if self.shift_size > 0:
            attn_x = torch.roll(shifted_x, shifts=(
                self.shift_size, self.shift_size), dims=(1, 2))
        else:
            attn_x = shifted_x
        attn_x = attn_x.view(b, h * w, c)

        # SSCAM
        x = shortcut + self.drop_path(attn_x)
        x = self.scam_layer(x, x_size)

        # FFN
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class AttenBlocks(nn.Module):
    """ A series of attention blocks for one DCAB.

    Args:
        dim (int): Number of input channels.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(self,
                 dim,
                 depth,
                 num_heads,
                 window_size,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 downsample=None):

        super().__init__()
        self.dim = dim
        self.depth = depth

        # build blocks
        self.blocks = nn.ModuleList([
            DCAL(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                i_layer=i
            ) for i in range(depth)
        ])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size, params):
        for blk in self.blocks:
            x = blk(x, x_size, params['rpi_sa'], params['attn_mask'])

        if self.downsample is not None:
            x = self.downsample(x)
        return x


class DCAB(nn.Module):
    """Diff Cross Attention Block (DCAB).

    Args:
        dim (int): Number of input channels.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        img_size: Input image size.
        patch_size: Patch size.
        resi_connection: The convolutional block before residual connection.
    """

    def __init__(self,
                 dim,
                 depth,
                 num_heads,
                 window_size,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 patch_size=4,
                 resi_connection='1conv'):
        super(DCAB, self).__init__()

        self.dim = dim

        self.residual_group = AttenBlocks(
            dim=dim,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            norm_layer=norm_layer,
            downsample=downsample)

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == 'identity':
            self.conv = nn.Identity()

        self.patch_embed = PatchEmbed(
            patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

        self.patch_unembed = PatchUnEmbed(
            patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

    def forward(self, x, x_size, params):
        return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size, params), x_size))) + x


class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding

    Args:
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        self.patch_size = to_2tuple(patch_size)

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        # B, C, H, W
        B, C, H, W = x.shape
        self.patches_resolution = [H // self.patch_size[0], W // self.patch_size[1]]
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]

        x = x.flatten(2).transpose(1, 2)  # b Ph*Pw c
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    r""" Image to Patch Unembedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        self.patch_size = to_2tuple(patch_size)
        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        x = x.transpose(1, 2).contiguous().view(x.shape[0], self.embed_dim, x_size[0], x_size[1])  # b Ph*Pw c
        return x


class Upsample(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(
                f'scale {scale} is not supported. ' 'Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)


class SSCAM(nn.Module):
    '''
    Sliding Stereo Cross-Attention Module (SSCAM)
    '''

    def __init__(self, c, win=3):
        super().__init__()
        self.scale = c ** -0.5
        self.win = win

        self.norm = nn.LayerNorm(c)
        self.l_proj1 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        self.r_proj1 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros(
            (1, c, 1, 1)), requires_grad=True)

        self.l_proj2 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        self.r_proj2 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)

        self.patch_embed = PatchEmbed(
            patch_size=1, in_chans=0, embed_dim=c, norm_layer=None)

    def forward(self, x, x_size):
        h, w = x_size
        b, _, c = x.shape

        # win = 1
        win = self.win

        x = self.norm(x)
        x = x.view(b, h, w, c).permute(
            0, 3, 1, 2).contiguous()  # [2b, c, h, w]
        x_l = x[:b // 2]
        x_r = x[b // 2:]

        Q_l = self.l_proj1(x_l)  # B, c, H, W
        Q_r_T = self.r_proj1(x_r)  # B, c, H, W (transposed)

        tmp_ones_ = torch.ones_like(Q_l, requires_grad=False)
        nn_Unfold = nn.Unfold(kernel_size=(
            win, w), padding=(win // 2, 0), stride=1)
        Q_l = nn_Unfold(Q_l)
        Q_r_T = nn_Unfold(Q_r_T)
        tmp_ones = nn_Unfold(tmp_ones_)

        Q_l = rearrange(Q_l, 'b (ch owh oww) nw -> (b nw) (owh oww) ch',
                        ch=c, owh=win, oww=w).contiguous()
        Q_r_T = rearrange(
            Q_r_T, 'b (ch owh oww) nw -> (b nw) (owh oww) ch', ch=c, owh=win, oww=w).contiguous()
        Q_r_T = Q_r_T.permute(0, 2, 1).contiguous()

        attention = torch.matmul(Q_l, Q_r_T) * self.scale

        V_l = self.l_proj2(x_l)
        V_r = self.r_proj2(x_r)
        V_l = nn_Unfold(V_l)
        V_r = nn_Unfold(V_r)
        V_l = rearrange(V_l, 'b (ch owh oww) nw -> (b nw) (owh oww) ch', ch=c, owh=win, oww=w).contiguous()
        V_r = rearrange(V_r, 'b (ch owh oww) nw -> (b nw) (owh oww) ch', ch=c, owh=win, oww=w).contiguous()

        nw = V_l.shape[0] // tmp_ones_.shape[0]
        F_r2l = torch.matmul(torch.softmax(attention, dim=-1), V_r)  # B, L, c
        F_l2r = torch.matmul(torch.softmax(attention.permute(0, 2, 1).contiguous(), dim=-1), V_l)  # B, L, c

        fold = torch.nn.Fold(output_size=(h, w), kernel_size=(win, w), padding=(win // 2, 0), stride=1)

        F_r2l = rearrange(F_r2l, '(b nw) (owh oww) ch -> b (ch owh oww) nw', b=b//2, ch=c, owh=win, oww=w).contiguous()
        F_l2r = rearrange(F_l2r, '(b nw) (owh oww) ch -> b (ch owh oww) nw', b=b//2, ch=c, owh=win, oww=w).contiguous()
        tmp_ones = fold(tmp_ones)

        F_r2l = fold(F_r2l) / tmp_ones
        F_l2r = fold(F_l2r) / tmp_ones

        # scale
        F_r2l = F_r2l * self.beta
        F_l2r = F_l2r * self.gamma

        out = torch.cat([x_l + F_r2l, x_r + F_l2r], 0)

        out = self.patch_embed(out)

        return out


class SSCAMWindow(nn.Module):
    ''' Sliding Stereo Cross-Attention Module with Window Attention '''

    def __init__(self, c, window_size=3, shift_size=0):
        super().__init__()
        self.scale = c ** -0.5
        # Square window size (can be extended to rectangular)
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm = nn.LayerNorm(c)
        self.l_proj1 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        self.r_proj1 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        self.l_proj2 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)
        self.r_proj2 = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0)

        # Learnable parameters
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros(
            (1, c, 1, 1)), requires_grad=True)

    def forward(self, x, x_size):
        H, W = x_size
        B, _, C = x.shape
        win_size = self.window_size

        # Normalize and convert to image format
        x = self.norm(x)
        x = x.view(B, H, W, C).permute(0, 3, 1, 2)  # [B, C, H, W]

        # Divide left and right views
        x_l = x[:B//2]  # [b, C, H, W]
        x_r = x[B//2:]  # [b, C, H, W]

        if self.shift_size > 0:
            x_l = torch.roll(x_l, shifts=-self.shift_size, dims=2)
            x_r = torch.roll(x_r, shifts=-self.shift_size, dims=2)
        else:
            x_l = x_l
            x_r = x_r

        #################################################
        # Convert to window format (B, C, H, W) -> (B, H, W, C)
        Q_l = self.l_proj1(x_l).permute(0, 2, 3, 1).contiguous()
        Q_r = self.r_proj1(x_r).permute(0, 2, 3, 1).contiguous()
        Q_l_win = window_partition(Q_l, (win_size, W))  # [nW*b, wh, ww, C]
        Q_l_win = Q_l_win.view(-1, win_size * W, C)
        Q_r_win = window_partition(Q_r, (win_size, W))  # [nW*b, wh, ww, C]
        Q_r_win = Q_r_win.view(-1, win_size * W, C)
        Q_r_win = Q_r_win.permute(0, 2, 1).contiguous()

        attention = torch.matmul(Q_l_win, Q_r_win) * self.scale  # [nW*b, wh*ww, wh*ww]

        V_l = self.l_proj2(x_l).permute(0, 2, 3, 1).contiguous()
        V_r = self.r_proj2(x_r).permute(0, 2, 3, 1).contiguous()
        V_l_win = window_partition(V_l, (win_size, W))  # [nW*b, wh, ww, C]
        V_l_win = V_l_win.view(-1, win_size * W, C)     # [nW*b, wh*ww, C]
        V_r_win = window_partition(V_r, (win_size, W))  # [nW*b, wh, ww, C]
        V_r_win = V_r_win.view(-1, win_size * W, C)

        F_r2l = torch.matmul(torch.softmax(
            attention, dim=-1), V_r_win)  # B, L, c
        F_l2r = torch.matmul(torch.softmax(attention.permute(
            0, 2, 1).contiguous(), dim=-1), V_l_win)  # B, L, c

        F_r2l = F_r2l.view(-1, win_size, W, C)
        F_l2r = F_l2r.view(-1, win_size, W, C)

        F_r2l = window_reverse(F_r2l, (win_size, W), H, W).permute(
            0, 3, 1, 2)  # [b, H, W, C] -> [b, C, H, W]
        F_l2r = window_reverse(F_l2r, (win_size, W), H, W).permute(
            0, 3, 1, 2)  # [b, H, W, C] -> [b, C, H, W]

        # scale
        out_l = x_l + F_r2l * self.beta
        out_r = x_r + F_l2r * self.gamma

        if self.shift_size > 0:
            out_l = torch.roll(out_l, shifts=self.shift_size, dims=2)
            out_r = torch.roll(out_r, shifts=self.shift_size, dims=2)
        else:
            out_l = out_l
            out_r = out_r

        out = torch.cat([out_l, out_r], 0)
        out = out.flatten(2).transpose(1, 2)  # [2b, L, C]
        #################################################

        return out


@ARCH_REGISTRY.register()
class DIFFSSR(nn.Module):
    def __init__(self,
                 patch_size=1,
                 in_chans=3,
                 embed_dim=96,
                 depths=(6, 6, 6, 6),
                 num_heads=(6, 6, 6, 6),
                 window_size=7,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 patch_norm=True,
                 upscale=2,
                 img_range=1.,
                 resi_connection='1conv',
                 **kwargs):
        super(DIFFSSR, self).__init__()

        self.window_size = window_size
        self.shift_size = window_size // 2

        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = upscale

        # relative position index
        relative_position_index_SA = self.calculate_rpi_sa()
        self.register_buffer('relative_position_index_SA', relative_position_index_SA)

        # 1, shallow feature extraction
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # 2, deep feature extraction
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        # merge non-overlapping patches into image
        self.patch_unembed = PatchUnEmbed(
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build Diff Cross Attention Block (DCAB)
        self.layers = nn.ModuleList()
        self.scam_layer = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = DCAB(
                dim=embed_dim,
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],  # no impact on SR results
                norm_layer=norm_layer,
                downsample=None,
                patch_size=patch_size,
                resi_connection=resi_connection)
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)

        # build the last conv layer in deep feature extraction
        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)

        # 3, high quality image reconstruction
        self.conv_before_upsample = nn.Sequential(
            nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
        self.upsample = Upsample(upscale, num_feat)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def calculate_rpi_sa(self):
        # calculate relative position index for SA
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - \
            coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(
            1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size - \
            1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        return relative_position_index

    def calculate_mask(self, x_size):
        # calculate attention mask for SW-MSA
        h, w = x_size
        img_mask = torch.zeros((1, h, w, 1))  # 1 h w 1
        h_slices = (slice(0, -self.window_size), slice(-self.window_size,
                                                       -self.shift_size), slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size), slice(-self.window_size,
                                                       -self.shift_size), slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        # nw, window_size, window_size, 1
        mask_windows = window_partition(
            img_mask, (self.window_size, self.window_size))
        mask_windows = mask_windows.view(-1,
                                         self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(
            attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        return attn_mask

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])

        # Calculate attention mask and relative position index in advance to speed up inference.
        # The original code is very time-cosuming for large window size.
        attn_mask = self.calculate_mask(x_size).to(x.device)
        params = {'attn_mask': attn_mask,
                  'rpi_sa': self.relative_position_index_SA}

        x = self.patch_embed(x)
        x = self.pos_drop(x)

        for i, layer in enumerate(self.layers):
            x = layer(x, x_size, params)

        x = self.norm(x)  # b seq_len c
        x = self.patch_unembed(x, x_size)

        return x

    def forward(self, x):
        b, c, h, w = x.shape
        # [B, 2C, H, W] -> [2B, C, H, W]
        x_l = x[:, :c // 2]
        x_r = x[:, c // 2:]
        x = torch.cat([x_l, x_r], 0)

        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        x = self.conv_first(x)
        x = self.conv_after_body(self.forward_features(x)) + x
        x = self.conv_before_upsample(x)
        x = self.conv_last(self.upsample(x))

        x = x / self.img_range + self.mean

        # [2B, C, H, W] -> [B, 2C, H, W]
        x = torch.cat([x[:b], x[b:]], 1)

        return x
