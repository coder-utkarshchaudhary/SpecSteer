"""PRISM-L3 recovery ablations with the same two-stream latent contract."""

import torch
from torch import nn
from torch.nn import functional as F

from modules.SpectralBranch import Decoder as SpectralDecoder
from modules.vae_our_variants import HSI_DualStream_PI_VAE_NL, SpatialDecoderNL, SpatialEncoderNL
from utils.config import settings


RECOVERY_ARMS = {
    "prism-mask": {"completion": True},
    "prism-mask-robust": {"completion": True, "matched_corruption": True},
    "prism-adapter": {"adapters": True},
    "prism-gate-shared": {"reliability": True, "wavelength_groups": False},
    "prism-gate": {"reliability": True},
    "prism-multiscale": {"multiscale": True},
    "prism-continuum": {"continuum": True},
    "prism-continuum-robust": {"residual_continuum": True, "matched_corruption": True},
    "prism-joint": {"completion": True, "adapters": True, "reliability": True},
    "prism-corruption-control": {"matched_corruption": True},
}


def random_pixel_mask(x, structured, generator=None, fraction=0.1):
    """Independent dropout or a rectangular hole with approximately the same area."""
    batch, height, width, _ = x.shape
    if not structured:
        return torch.rand((batch, height, width), device=x.device, generator=generator) < fraction
    side = fraction ** 0.5
    hole_h, hole_w = max(1, round(height * side)), max(1, round(width * side))
    top = torch.randint(height - hole_h + 1, (batch, 1, 1), device=x.device, generator=generator)
    left = torch.randint(width - hole_w + 1, (batch, 1, 1), device=x.device, generator=generator)
    rows = torch.arange(height, device=x.device)[None, :, None] - top
    cols = torch.arange(width, device=x.device)[None, None, :] - left
    return (rows >= 0) & (rows < hole_h) & (cols >= 0) & (cols < hole_w)


def zero_init(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class LatentAdapter(nn.Module):
    """Blind residual denoiser conditioned on latent energy and local residuals."""

    def __init__(self, channels, kernel):
        super().__init__()
        width = min(64, max(16, channels))
        self.body = nn.Sequential(
            nn.Conv2d(channels + 2, width, kernel, padding=kernel // 2),
            nn.GELU(),
            zero_init(nn.Conv2d(width, channels, 1)),
        )

    def forward(self, z):
        magnitude = z.abs().mean(dim=1, keepdim=True)
        detail = (z - F.avg_pool2d(z, 3, stride=1, padding=1, count_include_pad=False))
        features = torch.cat((z, magnitude, detail.abs().mean(dim=1, keepdim=True)), dim=1)
        return z + self.body(features)


class ReliabilityFusion(nn.Module):
    """Contextual gate with a shared weight and smooth spectral corrections."""

    def __init__(self, wavelength_groups):
        super().__init__()
        channels = settings.input_channels
        self.features = nn.Sequential(nn.Conv2d(2 * channels + 2, 32, 3, padding=1), nn.ReLU())
        self.wavelength_groups = wavelength_groups
        self.weights = nn.Conv2d(32, 9 if wavelength_groups else 1, 1)

    def forward(self, spatial, spectral, missing=None):
        disagreement = (spatial - spectral).abs().mean(dim=-1, keepdim=True)
        missing = torch.zeros_like(disagreement) if missing is None else missing[..., None].to(spatial.dtype)
        features = torch.cat((spatial, spectral, disagreement, missing), dim=-1)
        weights = self.weights(self.features(features.permute(0, 3, 1, 2))).permute(0, 2, 3, 1)
        if self.wavelength_groups:
            groups = F.interpolate(weights[..., 1:].reshape(-1, 1, 8), size=spatial.shape[-1],
                                   mode="linear", align_corners=True).reshape_as(spatial)
            weights = weights[..., :1] + groups
        # Autocast can promote the gate weights while the decoders return BF16.
        # lerp requires a tensor weight to match the decoder dtype.
        alpha = torch.sigmoid(weights).to(dtype=spectral.dtype)
        return torch.lerp(spectral, spatial, alpha)


class TwoScaleEncoder(SpatialEncoderNL):
    """Pack the 16x16 code into channels at 8x8 to keep the public latent shape."""

    def __init__(self):
        super().__init__()
        channels = settings.vae_our_spatial_latent_ch
        if settings.n_2D_conv_blocks != 3 or channels % 8:
            raise ValueError("Two-scale PRISM requires three spatial blocks and latent channels divisible by eight")
        self.latent_proj = nn.Conv2d(settings.conv_output_c, channels, 1)
        detail_width = settings.conv_output_c // 2
        self.detail = nn.Sequential(
            nn.Conv2d(detail_width, detail_width, 3, padding=1, groups=detail_width),
            nn.GELU(),
            nn.Conv2d(detail_width, channels // 4, 1),
        )

    def forward(self, x):
        features = self.conv2D_input(x.permute(0, 3, 1, 2))
        for layer in list(self.conv2D_block.children())[:-2]:
            features = layer(features)
        detail = F.pixel_unshuffle(self.detail(features), 2)
        coarse = self.latent_proj(self.conv2D_block[-1](self.conv2D_block[-2](features)))
        coarse_mu, coarse_logvar = coarse.chunk(2, dim=1)
        detail_mu, detail_logvar = detail.chunk(2, dim=1)
        return torch.cat((coarse_mu, detail_mu, coarse_logvar, detail_logvar), dim=1)


class TwoScaleDecoder(SpatialDecoderNL):
    def __init__(self):
        super().__init__()
        channels = settings.vae_our_spatial_latent_ch
        self.latent_expand = nn.Conv2d(channels // 2, self.grid_c, 1)
        self.detail = nn.Conv2d(channels // 8, self.grid_c // 2, 3, padding=1)

    def forward(self, z):
        coarse, detail = z.chunk(2, dim=1)
        features = self.latent_expand(coarse)
        features = self.transposeconv2D_block[1](self.transposeconv2D_block[0](features))
        features = features + self.detail(F.pixel_shuffle(detail, 2))
        for layer in list(self.transposeconv2D_block.children())[2:]:
            features = layer(features)
        return self.conv2D_output(features).permute(0, 2, 3, 1).sigmoid()


class ContinuumDecoder(nn.Module):
    """Smooth spectral envelope plus a learned local correction in logit space."""

    def __init__(self):
        super().__init__()
        self.continuum = nn.Conv2d(settings.spectral_latent_dim, 8, 1)
        self.local = SpectralDecoder()

    def forward(self, z):
        local = self.local(z)
        continuum = interpolate_continuum(self.continuum(z), local)
        return torch.sigmoid(continuum + 2.0 * (local - 0.5))


def interpolate_continuum(knots, reference):
    knots = knots.permute(0, 2, 3, 1).reshape(-1, 1, knots.shape[1])
    return F.interpolate(knots, size=reference.shape[-1], mode="linear",
                         align_corners=True).reshape_as(reference)


class ResidualContinuumDecoder(nn.Module):
    """Keep the original spectral logits and learn a smooth correction."""

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder
        self.continuum = zero_init(nn.Conv2d(settings.spectral_latent_dim, 8, 1))

    def forward(self, z):
        logits = self.decoder.forward_logits(z)
        correction = interpolate_continuum(self.continuum(z), logits)
        return torch.sigmoid(logits + correction.to(dtype=logits.dtype))


class PrismRecovery(HSI_DualStream_PI_VAE_NL):
    def __init__(self, *, completion=False, adapters=False, reliability=False,
                 multiscale=False, continuum=False, residual_continuum=False,
                 matched_corruption=False, wavelength_groups=True):
        super().__init__()
        self.completion = completion
        self.adapters = adapters
        self.reliability = reliability
        self.matched_corruption = matched_corruption
        self.posterior_mean = adapters and not (completion or reliability)
        self.mask_rng = torch.Generator().manual_seed(torch.initial_seed())
        if completion:
            self.mask_stem = nn.Conv2d(1, settings.reduced_dims, 3, padding=1, bias=False)
            self.complete = nn.Sequential(
                nn.Conv2d(settings.vae_our_spatial_latent_ch, 32, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(32, settings.spectral_latent_dim, 3, padding=1),
            )
        if adapters:
            self.adapter_s = LatentAdapter(settings.vae_our_spatial_latent_ch, 3)
            self.adapter_p = LatentAdapter(settings.spectral_latent_dim, 1)
        if reliability:
            self.fusion = ReliabilityFusion(wavelength_groups)
        if multiscale:
            self.spatial_stream.encoder = TwoScaleEncoder()
            self.spatial_stream.decoder = TwoScaleDecoder()
        if continuum:
            self.spectral_stream.decoder = ContinuumDecoder()
        if residual_continuum:
            self.spectral_stream.decoder = ResidualContinuumDecoder(self.spectral_stream.decoder)

    def initialize_frozen_backbone(self, state):
        """Load native L3 weights for the standalone adapter experiment."""
        if not self.adapters or self.completion or self.reliability:
            raise ValueError("Frozen L3 initialization is for prism-adapter")
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected or not missing or any(not name.startswith(("adapter_s.", "adapter_p.")) for name in missing):
            raise ValueError(f"Incompatible L3 checkpoint: missing={missing}, unexpected={unexpected}")
        self.requires_grad_(False)
        self.adapter_s.requires_grad_(True)
        self.adapter_p.requires_grad_(True)

    def _encode(self, x, missing):
        encoder = self.spatial_stream.encoder
        if self.completion and missing is not None:
            stem = encoder.conv2D_input(x.permute(0, 3, 1, 2))
            stem = stem + self.mask_stem(missing[:, None].to(x.dtype))
            spatial = encoder.latent_proj(encoder.conv2D_block(stem))
        else:
            spatial = encoder(x)
        return spatial, self.spectral_stream.encoder(x)

    def _decode(self, spatial, spectral, missing=None, zero_spatial=False):
        if zero_spatial:
            spatial = torch.zeros_like(spatial)
        if self.adapters:
            spatial, spectral = self.adapter_s(spatial), self.adapter_p(spectral)
        if self.completion and missing is not None:
            predicted = self.complete(spatial)
            predicted = F.interpolate(predicted, size=spectral.shape[-2:], mode="bilinear", align_corners=False)
            spectral = torch.where(missing[:, None], predicted.to(spectral.dtype), spectral)
        recon_s = self.spatial_stream.decoder(spatial)
        recon_p = self.spectral_stream.decoder(spectral)
        fused = self.fusion(recon_s, recon_p, missing) if self.reliability else self.fusion(recon_s, recon_p)
        return fused, recon_s, recon_p

    def forward(self, x, zero_spatial=False, missing=None, corrupt_latents=False):
        s_features, p_features = self._encode(x, missing)
        if self.posterior_mean:
            mu_s, logvar_s = s_features.chunk(2, dim=1)
            mu_p, logvar_p = p_features.chunk(2, dim=1)
            spatial, spectral = mu_s, mu_p
        else:
            spatial, mu_s, logvar_s = self.reparameterize(s_features)
            spectral, mu_p, logvar_p = self.reparameterize(p_features)
        if corrupt_latents:
            levels = spatial.new_tensor([0, 0, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0])
            sigma = levels[torch.randint(len(levels), (x.shape[0], 1, 1, 1), device=x.device)]
            spatial = spatial + sigma * torch.randn_like(spatial)
            spectral = spectral + sigma * torch.randn_like(spectral)
        decoded = self._decode(spatial, spectral, missing, zero_spatial=zero_spatial)
        return (*decoded, mu_s, logvar_s, mu_p, logvar_p)

    def loss_terms(self, x, beta=1e-3, lambda_physics=0.3, use_physics=True):
        missing = None
        mask_training = self.completion or self.matched_corruption
        if self.training and mask_training and torch.rand((), generator=self.mask_rng) < 0.5:
            fractions = (0.05, 0.1, 0.2, 0.3)
            fraction = fractions[int(torch.randint(len(fractions), (), generator=self.mask_rng))]
            structured = bool(torch.rand((), generator=self.mask_rng) < 0.5)
            missing = random_pixel_mask(x, structured=structured, fraction=fraction)
        observed = x if missing is None else x.masked_fill(missing[..., None], 0)
        noisy_training = self.training and (self.adapters or self.matched_corruption)
        outputs = self(observed, missing=missing, corrupt_latents=noisy_training)
        terms = self.reconstruction_terms(x, outputs, beta, lambda_physics, use_physics)
        if missing is not None and (self.completion or self.matched_corruption):
            error = (terms["recon"].float() - x.float()).square().mean(dim=-1)
            terms["loss"] = terms["loss"] + (error * missing).sum() / missing.sum().clamp_min(1)
        return terms

    @torch.no_grad()
    def reconstruct_observed(self, x, missing):
        features = self._encode(x, missing)
        spatial, spectral = (tensor.chunk(2, dim=1)[0] for tensor in features)
        return self._decode(spatial, spectral, missing if self.completion else None)[0]

    @torch.no_grad()
    def decode_latents(self, latents, zero_spatial=False):
        return self._decode(*latents, zero_spatial=zero_spatial)[0]
