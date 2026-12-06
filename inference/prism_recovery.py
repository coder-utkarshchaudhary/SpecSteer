"""Evaluate one checkpoint for the PRISM recovery grid on the packed test split."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from inference.downstream import lerp_latents
from inference.inference import _recon_metrics_ext_cfg, _sam_valid_min_energy, load_model
from inference.inference_final import ReconAccumulator
from inference.probes import _sam_per_pixel
from modules.vae_prism_recovery import random_pixel_mask
from utils.config import apply_dataset, settings
from utils.hyperparams import apply_hyperparams, load_hyperparams
from utils.training.dataloader import build_dataloader


SIGMAS = (0.01, 0.05, 0.1, 0.3, 0.5, 1.0)
DRAWS = (67, 69, 1234)
MASKS = ("random-10pct", "block-10pct")


class PixelErrors:
    def __init__(self):
        self.sse = self.angle = self.valid_angle = 0.0
        self.elements = self.pixels = self.valid_pixels = 0
        self.valid_sse = 0.0

    def update(self, squared_error, angle, valid, region=None):
        if region is not None:
            squared_error, angle, valid = squared_error[region], angle[region], valid[region]
        self.sse += float(squared_error.sum())
        self.elements += squared_error.numel()
        self.pixels += angle.numel()
        self.angle += float(angle.sum())
        self.valid_pixels += int(valid.sum())
        self.valid_angle += float(angle.masked_fill(~valid, 0).sum())
        self.valid_sse += float(squared_error.masked_fill(~valid[..., None], 0).sum())

    def result(self, bands):
        mse = self.sse / self.elements if self.elements else None
        valid_mse = self.valid_sse / (self.valid_pixels * bands) if self.valid_pixels else None
        return {
            "mse": mse,
            "psnr": -10 * math.log10(max(mse, 1e-12)) if mse is not None else None,
            "psnr_valid": -10 * math.log10(max(valid_mse, 1e-12)) if valid_mse is not None else None,
            "sam_rad": self.angle / self.pixels if self.pixels else None,
            "sam_valid": self.valid_angle / self.valid_pixels if self.valid_pixels else None,
            "pixels": self.pixels,
            "valid_pixels": self.valid_pixels,
        }


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def decode_observed(model, x, missing=None):
    if missing is not None:
        x = x.masked_fill(missing[..., None], 0)
        if hasattr(model, "reconstruct_observed"):
            return model.reconstruct_observed(x, missing)
    return model.decode_latents(model.encode_latents(x))


def spectral_diagnostic(x, recon):
    """Band-index derivative error without an assumed sensor wavelength grid."""
    residual = recon.diff(dim=-1) - x.diff(dim=-1)
    return float(residual.abs().sum()), residual.numel()


def interpolation(model, dataset, device, min_energy):
    pairs = min(16, len(dataset) // 2)
    if not pairs:
        return {"pairs": 0}
    indices = np.random.default_rng(2026).choice(len(dataset), 2 * pairs, replace=False)
    jaggedness, length, endpoint_angles, occupancy = [], [], [], []
    for first, second in indices.reshape(-1, 2):
        x = torch.stack((dataset[int(first)], dataset[int(second)])).to(device)
        latents = model.encode_latents(x)
        occupancy.append([float(z.float().std()) for z in latents])
        point = (x.shape[1] // 2, x.shape[2] // 2)
        targets = x[:, point[0], point[1]]
        z_a, z_b = [z[:1] for z in latents], [z[1:] for z in latents]
        spectra = torch.stack([
            model.decode_latents(lerp_latents(z_a, z_b, step / 10))[0, point[0], point[1]]
            for step in range(11)
        ])
        jaggedness.append(float(spectra.diff(n=2, dim=0).norm(dim=-1).mean()))
        length.append(float(spectra.diff(dim=0).norm(dim=-1).sum()))
        valid = targets.square().sum(dim=-1) >= min_energy
        endpoint_angles.extend(_sam_per_pixel(targets, spectra[[10, 0]])[valid].tolist())
    latent_std = np.mean(occupancy, axis=0)
    mean_path = float(np.mean(length))
    mean_jag = float(np.mean(jaggedness))
    return {
        "pairs": pairs, "jaggedness": mean_jag, "path_length": mean_path,
        "jaggedness_per_path": mean_jag / mean_path if mean_path > 1e-8 else None,
        "endpoint_sam_valid": float(np.mean(endpoint_angles)) if endpoint_angles else None,
        "spectral_latent_std": float(latent_std[-1]),
        "spatial_latent_std": float(latent_std[0]) if len(latent_std) == 2 else None,
    }


@torch.inference_mode()
def latent_scales(model, loader, device):
    sums, squares, count = None, None, None
    for x in loader:
        latents = [z.float() for z in model.encode_latents(x.to(device, non_blocking=True))]
        batch_sums = [z.sum(dim=(0, 2, 3), keepdim=True) for z in latents]
        batch_sq = [z.square().sum(dim=(0, 2, 3), keepdim=True) for z in latents]
        sums = batch_sums if sums is None else [a + b for a, b in zip(sums, batch_sums)]
        squares = batch_sq if squares is None else [a + b for a, b in zip(squares, batch_sq)]
        if count is None:
            count = [0] * len(latents)
        for i, z in enumerate(latents):
            count[i] += z.numel() // z.shape[1]
    if not count:
        raise ValueError("A nonempty training shard is required to scale latent noise")
    return [(sq / n - (total / n).square()).clamp_min(1e-8).sqrt()
            for sq, total, n in zip(squares, sums, count)]


@torch.inference_mode()
def evaluate(model, loader, device, input_noise, scales):
    min_energy = _sam_valid_min_energy()
    recon = ReconAccumulator(min_energy, _recon_metrics_ext_cfg())
    noise_modes = ["latent"]
    if scales is not None:
        noise_modes.append("latent-relative")
    if input_noise:
        noise_modes.append("input")
    noise = {(mode, seed, sigma): PixelErrors()
             for mode in noise_modes for seed in DRAWS for sigma in SIGMAS}
    noise_rng = {(mode, seed): generator(device, seed) for mode in noise_modes for seed in DRAWS}
    masks = {(kind, seed, region): PixelErrors() for kind in MASKS for seed in DRAWS
             for region in ("whole", "hole", "observed")}
    mask_rng = {(kind, seed): generator(device, seed) for kind in MASKS for seed in DRAWS}
    derivative_sum, derivative_count = 0.0, 0
    latent_elements = bands = None
    for index, x in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        bands = x.shape[-1]
        valid = x.square().sum(dim=-1) >= min_energy
        latents = model.encode_latents(x)
        latent_elements = sum(z[0].numel() for z in latents)
        clean = model.decode_latents(latents)
        recon.update(x, clean)
        error, count = spectral_diagnostic(x, clean)
        derivative_sum += error
        derivative_count += count
        for (mode, seed), rng in noise_rng.items():
            if mode != "input":
                epsilon = [torch.randn(z.shape, dtype=z.dtype, device=device, generator=rng) for z in latents]
                if mode == "latent-relative":
                    epsilon = [e * scale for e, scale in zip(epsilon, scales)]
            else:
                input_delta = torch.randn(x.shape, dtype=x.dtype, device=device, generator=rng)
                input_delta *= x.std(dim=(1, 2), keepdim=True)
            for sigma in SIGMAS:
                if mode != "input":
                    predicted = model.decode_latents([z + sigma * e for z, e in zip(latents, epsilon)])
                else:
                    predicted = decode_observed(model, x + sigma * input_delta)
                noise[mode, seed, sigma].update((predicted - x).square(), _sam_per_pixel(x, predicted), valid)
        for (kind, seed), rng in mask_rng.items():
            missing = random_pixel_mask(x, kind == MASKS[1], rng)
            restored = decode_observed(model, x, missing)
            squared_error = (restored - x).square()
            angles = _sam_per_pixel(x, restored)
            for region, pixels in (("whole", None), ("hole", missing), ("observed", ~missing)):
                masks[kind, seed, region].update(squared_error, angles, valid, pixels)
        if index % 100 == 0:
            print(f"Evaluated {index}/{len(loader)} test batches", flush=True)
    clean_result = recon.result()
    if not derivative_count or bands is None:
        raise ValueError("Evaluation requires at least one test patch with multiple sensor bands")
    clean_result.update(band_difference_mae=derivative_sum / derivative_count,
                        latent_elements=latent_elements)
    return {
        "reconstruction": clean_result,
        "noise": noise_results(noise, bands, clean_result),
        "missing_pixels": [{"mask": kind, "draw": seed, "region": region, **scores.result(bands)}
                           for (kind, seed, region), scores in masks.items()],
        "interpolation": interpolation(model, loader.dataset, device, min_energy),
    }


def noise_results(noise, bands, clean):
    rows = []
    for (mode, draw, sigma), scores in noise.items():
        row = scores.result(bands)
        rows.append({"mode": mode, "draw": draw, "sigma": sigma, **row,
                     "psnr_drop": clean["psnr"] - row["psnr"],
                     "sam_valid_increase": row["sam_valid"] - clean["sam_valid"]
                     if row["sam_valid"] is not None and math.isfinite(clean["sam_valid"]) else None})
    return rows


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def subset_loader(loader, limit):
    indices = np.random.default_rng(2026).permutation(len(loader.dataset))[:limit]
    subset = Subset(loader.dataset, sorted(int(index) for index in indices))
    return DataLoader(subset, batch_size=loader.batch_size, num_workers=loader.num_workers,
                      pin_memory=loader.pin_memory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--packed-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--limit-test", type=int, default=0)
    parser.add_argument("--input-noise", action="store_true")
    parser.add_argument("--relative-noise", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    apply_dataset(args.dataset)
    apply_hyperparams(settings, load_hyperparams(args.dataset))
    if not (args.packed_root / "test.npy").is_file():
        raise FileNotFoundError(f"Expected packed test shard in {args.packed_root}")
    loader = build_dataloader(args.dataset, "test", packed_root=args.packed_root,
                              shuffle=False, batch_size=args.batch_size, num_workers=args.num_workers)
    if args.limit_test:
        loader = subset_loader(loader, args.limit_test)
    model, metadata = load_model(args.model, args.checkpoint, device)
    if metadata.get("seed") != args.seed or metadata.get("dataset") != args.dataset or metadata.get("model") != args.model:
        raise ValueError(f"Checkpoint metadata does not match the requested cell: {args.checkpoint}")
    scales = None
    if args.relative_noise:
        train = build_dataloader(args.dataset, "train", packed_root=args.packed_root,
                                 shuffle=False, batch_size=args.batch_size, num_workers=args.num_workers)
        scales = latent_scales(model, subset_loader(train, 64), device)
    result = {
        "dataset": args.dataset, "model": args.model, "seed": args.seed,
        "checkpoint": str(args.checkpoint), "checkpoint_epoch": metadata["epoch"],
        "trainable_parameters": metadata.get("trainable_parameters"),
        "peak_cuda_reserved_bytes_at_checkpoint": metadata.get("peak_cuda_reserved_bytes"),
        "relative_noise_train_channel_std": [scale.flatten().tolist() for scale in scales] if scales else None,
        **evaluate(model, loader, device, args.input_noise, scales),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(finite_json(result), indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(args.out)


if __name__ == "__main__":
    main()
