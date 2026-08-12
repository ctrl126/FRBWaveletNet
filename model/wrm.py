import torch
import torch.nn as nn
from timm.layers import LayerNorm2d

from model.wavelet import create_wavelet_filter, wavelet_transform, inverse_wavelet_transform


def get_gn_groups(C: int) -> int:
    g = min(32, C // 4)

    while g > 1 and (C % g != 0):
        g -= 1
    return max(g, 1)

def get_norm(channels, type='gn'):
    if type == 'bn':
        return nn.BatchNorm2d(channels, eps=1e-3, momentum=0.1)
    elif type == 'gn':
        return nn.GroupNorm(num_groups=get_gn_groups(channels), num_channels=channels)
    elif type == 'ln':
        return LayerNorm2d(channels)

def get_act(type='relu'):
    if type == 'relu':
        return nn.ReLU(inplace=True)
    elif type == 'silu':
        return nn.SiLU(inplace=True)

class WaveletResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels=None,
        wave="haar",
        stride=1,
        downsample=False,
        norm_type="gn",
        act_type="relu",
    ):
        super().__init__()
        self.stride = stride
        self.downsample = downsample or (stride != 1)

        out_channels = out_channels or in_channels
        self.in_channels = in_channels
        self.out_channels = out_channels

        if (not self.downsample) and (out_channels != in_channels):
            raise ValueError(
                f"WRM expects out_channels == in_channels when not downsampling. "
                f"Got in={in_channels}, out={out_channels}."
            )

        # normal block: main_c = in_channels
        # downsample block: main_c = out_channels
        main_c = out_channels if self.downsample else in_channels
        self.main_c = main_c

        # wavelet filters
        dec_filters, rec_filters = create_wavelet_filter(
            wave, main_c, main_c, torch.float32
        )
        self.register_buffer("dec_filters", dec_filters, persistent=False)
        self.register_buffer("rec_filters", rec_filters, persistent=False)

        # Main branch
        pre_stride = 2 if self.downsample else 1

        self.preconv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                main_c,
                kernel_size=3,
                stride=pre_stride,
                padding=1,
                bias=False,
            ),
            get_norm(main_c, type=norm_type),
            get_act(type=act_type),
        )

        self.spatial_main = nn.Sequential(
            nn.Conv2d(main_c, main_c, kernel_size=3, padding=1, bias=False),
            get_norm(main_c, type=norm_type),
        )

        # Wavelet Recomposition Block (WRCB)
        self.ll_proj = nn.Sequential(
            nn.Conv2d(main_c, main_c, kernel_size=1, bias=False),
            get_norm(main_c, type=norm_type),
            get_act(type=act_type),
        )

        self.hf_proj = nn.Sequential(
            nn.Conv2d(main_c, main_c, kernel_size=1, bias=False),
            get_norm(main_c, type=norm_type),
            get_act(type=act_type),
        )

        two_c = main_c * 2
        four_c = main_c * 4

        self.recomp = nn.Sequential(
            nn.Conv2d(two_c, two_c, kernel_size=3, padding=1, groups=two_c, bias=False),
            get_norm(two_c, type=norm_type),
            get_act(type=act_type),
            nn.Conv2d(two_c, four_c, kernel_size=1, bias=False),
            get_norm(four_c, type=norm_type),
        )

        self.sb_gamma = nn.Parameter(torch.tensor(1e-3))

        self.act = get_act(type=act_type)

        # Shortcut
        if self.downsample:
            self.shortcut_down = nn.Sequential(
                nn.AvgPool2d(kernel_size=2, stride=2),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                get_norm(out_channels, type=norm_type),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Main branch
        x_pre = self.preconv(x)          # normal: [B,C,H,W], downsample: [B,outC,H/2,W/2]
        spatial = self.spatial_main(x_pre)

        # WRCB
        dec_f = self.dec_filters.to(x.device).type(x.dtype)
        rec_f = self.rec_filters.to(x.device).type(x.dtype)

        x_w = wavelet_transform(x_pre, dec_f)   # [B, main_c, 4, h/2, w/2]
        ll = x_w[:, :, 0]
        lh = x_w[:, :, 1]
        hl = x_w[:, :, 2]
        hh = x_w[:, :, 3]

        hf_mix = lh + hl + hh

        # WF
        ll_feat = self.ll_proj(ll)
        hf_feat = self.hf_proj(hf_mix)
        x2 = torch.cat([ll_feat, hf_feat], dim=1)   # [B, 2*main_c, h/2, w/2]

        delta_w = self.recomp(x2)                   # [B, 4*main_c, h/2, w/2]

        B, _, H2, W2 = delta_w.shape
        delta_w = delta_w.view(B, self.main_c, 4, H2, W2)

        wr = inverse_wavelet_transform(delta_w, rec_f)   # [B, main_c, h, w]

        # Fusion
        out = spatial + wr * self.sb_gamma

        # Output
        if self.downsample:
            out = out + self.shortcut_down(x)
            return self.act(out)

        return self.act(out + x)


class ConvResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels=None,
        stride=1,
        downsample=False,
        norm_type="gn",
        act_type="relu",
        **kwargs,
    ):
        super().__init__()
        self.stride = stride
        self.downsample = downsample or (stride != 1)

        out_channels = out_channels or in_channels
        self.in_channels = in_channels
        self.out_channels = out_channels

        if (not self.downsample) and (out_channels != in_channels):
            raise ValueError(
                f"ConvResidualBlock expects out_channels == in_channels when not downsampling. "
                f"Got in={in_channels}, out={out_channels}."
            )

        main_c = out_channels if self.downsample else in_channels
        self.main_c = main_c

        pre_stride = self.stride if self.downsample else 1

        self.preconv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                main_c,
                kernel_size=3,
                stride=pre_stride,
                padding=1,
                bias=False,
            ),
            get_norm(main_c, type=norm_type),
            get_act(type=act_type),
        )

        self.spatial_main = nn.Sequential(
            nn.Conv2d(main_c, main_c, kernel_size=3, padding=1, bias=False),
            get_norm(main_c, type=norm_type),
        )

        self.act = get_act(type=act_type)

        if self.downsample:
            self.shortcut_down = nn.Sequential(
                nn.AvgPool2d(kernel_size=self.stride, stride=self.stride),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
                get_norm(out_channels, type=norm_type),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pre = self.preconv(x)
        out = self.spatial_main(x_pre)

        if self.downsample:
            out = out + self.shortcut_down(x)
            return self.act(out)

        return self.act(out + x)
