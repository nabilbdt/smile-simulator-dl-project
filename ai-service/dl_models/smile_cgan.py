from __future__ import annotations

import torch
import torch.nn as nn


class FiLMResidualBlock(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) Residual Block.
    Conditions internal convolutional feature maps on the selected dental treatment
    vector c in R^3 ([whitening, aligners, veneers]):
        h_out = gamma(c) * InstanceNorm(Conv(x)) + beta(c)
    """

    def __init__(self, channels: int, cond_dim: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(channels)

        self.film = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.film(cond).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=1)

        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        h = (1.0 + gamma) * h + beta
        return self.act(x + h)


class ConditionalSmileGenerator(nn.Module):
    """
    FiLM-Conditioned Residual Encoder-Decoder Generator for Multi-Treatment Dental Inpainting.
    Inputs:
      - mouth_rgb:  (B, 3, 256, 256) in [-1, 1]
      - mouth_mask: (B, 1, 256, 256) binary inner-lip mask in [0, 1]
      - cond_vec:   (B, 3) one-hot treatment conditioning ([1,0,0]=Whitening, [0,1,0]=Aligners, [0,0,1]=Veneers)
    Output:
      - synthesized_mouth_rgb: (B, 3, 256, 256) in [-1, 1], masked residually onto unedited outer lip pixels.
    """

    def __init__(self, cond_dim: int = 3, base_ch: int = 48) -> None:
        super().__init__()
        # 4 input channels: RGB (3) + inner-mouth mask (1)
        self.stem = nn.Sequential(
            nn.Conv2d(4, base_ch, kernel_size=7, padding=3, bias=False),
            nn.InstanceNorm2d(base_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base_ch * 2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base_ch * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # 5 FiLM-conditioned bottleneck blocks modulate tooth geometry & enamel reflectance
        self.res_blocks = nn.ModuleList(
            [FiLMResidualBlock(base_ch * 4, cond_dim=cond_dim) for _ in range(5)]
        )

        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base_ch * 2),
            nn.ReLU(inplace=True),
        )
        self.fuse2 = nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=3, padding=1)

        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base_ch),
            nn.ReLU(inplace=True),
        )
        self.fuse1 = nn.Conv2d(base_ch * 2, base_ch, kernel_size=3, padding=1)

        self.out_head = nn.Sequential(
            nn.Conv2d(base_ch, 3, kernel_size=7, padding=3),
            nn.Tanh(),
        )

    def forward(
        self,
        mouth_rgb: torch.Tensor,
        mouth_mask: torch.Tensor,
        cond_vec: torch.Tensor,
    ) -> torch.Tensor:
        s0 = self.stem(torch.cat([mouth_rgb, mouth_mask], dim=1))
        d1 = self.down1(s0)
        h = self.down2(d1)

        for block in self.res_blocks:
            h = block(h, cond_vec)

        u2 = self.up2(h)
        u2 = self.fuse2(torch.cat([u2, d1], dim=1))

        u1 = self.up1(u2)
        u1 = self.fuse1(torch.cat([u1, s0], dim=1))

        raw_out = self.out_head(u1)
        # Hard architectural guarantee: network only modifies inside mouth_mask
        return mouth_mask * raw_out + (1.0 - mouth_mask) * mouth_rgb


class PatchGANDiscriminator(nn.Module):
    """
    70x70 Markovian PatchGAN Discriminator conditioned on image + mask + treatment map.
    Penalizes unrealistic tooth textures, blurry incisal edges, and lip boundary artifacts.
    """

    def __init__(self, cond_dim: int = 3, base_ch: int = 48) -> None:
        super().__init__()
        in_ch = 3 + 1 + cond_dim  # RGB + mask + spatially-broadcast treatment vector
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base_ch * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base_ch * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_ch * 4, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(
        self,
        mouth_rgb: torch.Tensor,
        mouth_mask: torch.Tensor,
        cond_vec: torch.Tensor,
    ) -> torch.Tensor:
        b, _, h, w = mouth_rgb.shape
        cond_map = cond_vec.view(b, -1, 1, 1).expand(b, cond_vec.shape[1], h, w)
        x = torch.cat([mouth_rgb, mouth_mask, cond_map], dim=1)
        return self.net(x)
