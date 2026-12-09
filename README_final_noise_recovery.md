# PRISM final noise recovery

The supplemental sweep compares 21 dataset, model and loss combinations at six noise levels. PRISM leads PSNR at the lowest noise level on IIRS and AVIRIS, and SAM-valid at the two lowest noise levels on CRISM. The performance at higher noise makes robustness the next architectural priority.

## How to read the tables

Each cell gives **SAM-valid (rad) ? / raw SAM (rad) ? / PSNR (dB) ?**. Values are bolded when they are best at that dataset and noise level. Rankings use the source precision. **Bold model and loss names** identify the overall leaders by number of wins across the 12 primary comparisons (SAM-valid and PSNR at six levels, with equal weight). Raw SAM is shown as a diagnostic because it is sensitive to near-zero spectra, especially on CRISM. A win count describes this sweep and gives equal weight to small and large differences.

The CSV is `noise-recovery (1).csv`. It calls PRISM `vae-our-nl` and labels CRISM `CRIMS`. Physics is the SAM-regularized objective. ELBO is the CSV's `standard` setting.

The [December runner](scripts/run_exp.sh#L10) specifies latent Gaussian noise and matches the six levels and four model names in the CSV. The CSV has no mode or checkpoint coverage fields, so the latent interpretation rests on that match. Archive the run log or per-cell cache with any paper revision. The CSV has different scores at overlapping levels from the older report and should be cited as its own sweep. [Evaluation code](inference/inference_final.py#L705)

## IIRS

**Overall leaders** ? 2D Spatial VAE (Physics) and 1D Pixelwise VAE (Physics) (5/12 primary wins each).

| Model | Loss | ? = 0.01 | ? = 0.05 | ? = 0.1 | ? = 0.3 | ? = 0.5 | ? = 1.0 |
|---|---|---:|---:|---:|---:|---:|---:|
| PRISM | Physics | 0.11693 / 0.12170 / **40.98** | 0.12027 / 0.12502 / 40.81 | 0.12928 / 0.13399 / 40.34 | 0.19175 / 0.19622 / 36.99 | 0.26890 / 0.27316 / 33.61 | 0.44808 / 0.45182 / 28.39 |
| **2D Spatial VAE** | **Physics** | 0.16713 / 0.17165 / 40.88 | 0.16755 / 0.17208 / **40.86** | 0.16885 / 0.17336 / **40.79** | 0.18051 / 0.18498 / **40.10** | 0.19811 / 0.20251 / **38.99** | **0.25177** / **0.25596** / 35.75 |
| 2D Spatial VAE | ELBO | 0.41842 / 0.42146 / 12.89 | 0.41638 / 0.41944 / 13.01 | 0.41063 / 0.41372 / 13.37 | 0.37088 / 0.37419 / 16.31 | 0.32743 / 0.33099 / 20.93 | 0.29357 / 0.29737 / 35.25 |
| **1D Pixelwise VAE** | **Physics** | **0.11532** / **0.12012** / 34.91 | **0.11680** / **0.12159** / 34.88 | **0.12107** / **0.12584** / 34.79 | **0.15317** / **0.15779** / 34.10 | **0.19479** / **0.19920** / 33.20 | 0.31111 / 0.31496 / 30.94 |
| 1D Pixelwise VAE | ELBO | 0.27825 / 0.28207 / 36.30 | 0.27826 / 0.28208 / 36.29 | 0.27831 / 0.28213 / 36.23 | 0.27889 / 0.28271 / 35.73 | 0.28034 / 0.28415 / 34.88 | 0.28963 / 0.29340 / 32.37 |
| 3D Spatio-Spectral VAE | Physics | 0.19696 / 0.20144 / 40.25 | 0.19772 / 0.20221 / 40.23 | 0.20003 / 0.20458 / 40.16 | 0.22238 / 0.22726 / 39.49 | 0.25981 / 0.26499 / 38.39 | 0.39407 / 0.39927 / 34.92 |
| 3D Spatio-Spectral VAE | ELBO | 0.31023 / 0.31457 / 36.33 | 0.30989 / 0.31423 / 36.35 | 0.30890 / 0.31324 / 36.38 | 0.30185 / 0.30614 / 36.66 | 0.29794 / 0.30218 / 36.93 | 0.33005 / 0.33420 / **36.14** |

## AVIRIS

**Overall leader** ? 1D Pixelwise VAE (Physics) (7/12 primary wins).

| Model | Loss | ? = 0.01 | ? = 0.05 | ? = 0.1 | ? = 0.3 | ? = 0.5 | ? = 1.0 |
|---|---|---:|---:|---:|---:|---:|---:|
| PRISM | Physics | 0.02806 / 0.02876 / **36.92** | 0.03013 / 0.03083 / 35.26 | 0.03550 / 0.03619 / 32.49 | 0.06895 / 0.06963 / 24.91 | 0.10832 / 0.10899 / 20.72 | 0.21109 / 0.21171 / 15.25 |
| 2D Spatial VAE | Physics | 0.18017 / 0.18080 / 15.39 | 0.18117 / 0.18180 / 15.37 | 0.18140 / 0.18203 / 15.37 | 0.15428 / 0.15492 / 15.81 | 0.12445 / 0.12510 / 16.31 | 0.09561 / 0.09628 / 16.97 |
| 2D Spatial VAE | ELBO | 0.12000 / 0.12066 / 20.51 | 0.11984 / 0.12050 / 20.52 | 0.11930 / 0.11996 / 20.56 | 0.11293 / 0.11360 / 21.01 | 0.09760 / 0.09827 / 22.36 | **0.07885** / **0.07953** / **25.13** |
| **1D Pixelwise VAE** | **Physics** | **0.02744** / **0.02815** / 36.89 | **0.02785** / **0.02855** / **35.75** | **0.02900** / **0.02970** / **33.95** | **0.03787** / **0.03856** / 28.24 | **0.05025** / **0.05094** / 24.00 | 0.08650 / 0.08718 / 17.50 |
| 1D Pixelwise VAE | ELBO | 0.04293 / 0.04362 / 34.29 | 0.04337 / 0.04407 / 33.49 | 0.04458 / 0.04527 / 32.14 | 0.05331 / 0.05400 / 27.44 | 0.06507 / 0.06576 / 23.52 | 0.09884 / 0.09951 / 17.05 |
| 3D Spatio-Spectral VAE | Physics | 0.03459 / 0.03529 / 34.31 | 0.03593 / 0.03663 / 34.10 | 0.03969 / 0.04038 / 33.52 | 0.06754 / 0.06822 / **29.87** | 0.10570 / 0.10637 / **26.41** | 0.22560 / 0.22622 / 20.16 |
| 3D Spatio-Spectral VAE | ELBO | 0.04998 / 0.05067 / 32.78 | 0.05078 / 0.05147 / 32.69 | 0.05338 / 0.05407 / 32.37 | 0.12491 / 0.12557 / 26.02 | 0.30091 / 0.30149 / 18.87 | 0.65814 / 0.65855 / 12.01 |

## CRISM

**Overall leader** ? 3D Spatio-Spectral VAE (ELBO) (5/12 primary wins).

| Model | Loss | ? = 0.01 | ? = 0.05 | ? = 0.1 | ? = 0.3 | ? = 0.5 | ? = 1.0 |
|---|---|---:|---:|---:|---:|---:|---:|
| PRISM | Physics | **0.04091** / **0.62993** / 39.26 | **0.04469** / **0.63221** / 36.94 | 0.05266 / **0.63702** / 34.41 | 0.09284 / 0.66141 / 28.40 | 0.13587 / 0.68783 / 24.59 | 0.24516 / 0.75622 / 17.59 |
| 2D Spatial VAE | Physics | 0.15633 / 0.69999 / 20.39 | 0.15628 / 0.69994 / 20.42 | 0.15606 / 0.69976 / 20.49 | 0.14817 / 0.69473 / 21.62 | 0.12653 / 0.68157 / 24.25 | 0.14415 / 0.69264 / 25.17 |
| 2D Spatial VAE | ELBO | 0.15691 / 0.70878 / 31.63 | 0.15676 / 0.70869 / 31.63 | 0.15629 / 0.70839 / 31.61 | 0.14830 / 0.70316 / 31.60 | 0.12915 / 0.69054 / 32.12 | **0.10202** / 0.67220 / **31.97** |
| 1D Pixelwise VAE | Physics | 0.05708 / 0.64006 / 34.59 | 0.05729 / 0.64019 / 34.46 | 0.05795 / 0.64057 / 34.09 | **0.06378** / **0.64404** / 31.53 | **0.07325** / **0.64974** / 26.57 | 0.10511 / **0.66931** / 16.34 |
| 1D Pixelwise VAE | ELBO | 0.07412 / 0.65567 / 38.79 | 0.07444 / 0.65586 / 38.62 | 0.07537 / 0.65640 / 38.17 | 0.08354 / 0.66111 / 33.75 | 0.09767 / 0.66910 / 22.57 | 0.14210 / 0.69455 / 13.57 |
| 3D Spatio-Spectral VAE | Physics | 0.04373 / 0.63667 / 38.17 | 0.04604 / 0.63810 / 37.94 | **0.05156** / 0.64161 / 37.39 | 0.08347 / 0.66235 / 34.71 | 0.12046 / 0.68688 / 32.26 | 0.21921 / 0.75109 / 26.58 |
| **3D Spatio-Spectral VAE** | **ELBO** | 0.06221 / 0.66506 / **40.16** | 0.06394 / 0.66610 / **39.98** | 0.06847 / 0.66881 / **39.51** | 0.09852 / 0.68669 / **36.78** | 0.13883 / 0.71015 / **32.94** | 0.27359 / 0.78982 / 23.81 |

## What the results say about PRISM

- **IIRS.** PRISM reaches 40.98 dB at σ = 0.01 and remains strong at low noise. The 1D Physics model leads in SAM-valid through σ = 0.5, while the 2D Physics model leads in PSNR from σ = 0.05 through 0.5. PRISM falls to 28.39 dB at σ = 1.0. Preserve the L3 spatial stem and test the two latent streams independently before changing the backbone.
- **AVIRIS.** PRISM's 36.92 dB at σ = 0.01 leads by 0.025 dB at source precision. The 1D Physics VAE leads in SAM-valid through σ = 0.5, and the 3D Physics VAE leads in PSNR at σ = 0.3 and 0.5. This dataset is the strongest first test of reliability-aware fusion.
- **CRISM.** PRISM's SAM-valid leads at σ = 0.01 and 0.05. Its raw-SAM lead extends to σ = 0.1, where the 3D Physics VAE has the lower SAM-valid. Use SAM-valid to rank spectral recovery and track background artefacts separately. At σ = 0.5, PRISM trails the 3D ELBO VAE by 8.35 dB.
- **Missing pixels.** At 10% random dropout, the report's whole-cube PRISM PSNR drops by 1.48 dB on IIRS, 19.84 dB on AVIRIS and 15.44 dB on CRISM. PRISM reaches 16.05 and 17.99 dB on masked AVIRIS and CRISM, where the 3D Physics VAE reaches 21.94 and 25.59 dB. The pixelwise spectral encoder receives a zero spectrum at a fully missing pixel. A spatially informed predictor at that location directly addresses the failure. These measurements are from one checkpoint seed and score the entire cube. [Project write-up, Tables 23–24](BTP_Project.pdf) · [Missing-pixel evaluator](inference/inference_missing_pixels.py#L101)
- **Clean reconstruction.** The matched L2–L3 comparison gained 8.46 dB on IIRS after switching the spatial input and output to 3×3 convolutions. Retain those layers. The later PCTF results give stronger reasons to test better routing and branch predictions than to tighten the angular constraint again. The historical fusion grid changed gate context and band sharing together, and some arms stopped early. [Project write-up, L3 and Table 18](BTP_Project.pdf) · [Fusion study audit](docs/results_2026-11-18_pctf_grid.md#6-code-and-evaluation-setup-audit-added-2026-11-20)

## Which L4–L8 results should the next experiments beat?

**L3 is the reference for the new run.** L4 and L6 remain historical comparisons. The five architectures below are proposals. Their gains over any PRISM checkpoint still need measurement. The numbers here come from the historical fusion grid. Compare clean rows within its test split and noisy rows within its eight-patch diagnostic. The supplemental six-σ CSV above covers a different model grid.

| Historical variant | Result worth carrying forward | Role in the next comparison |
|---|---|---|
| **L4 · fixed 50/50 + SAM** | At latent σ = 0.5, AVIRIS reached **25.89 vs 20.84 dB** for L3, and CRISM reached **23.58 vs 18.49 dB**. On clean test data it gave up 1.58 and 3.57 dB, respectively. | The historical probe motivates evaluating noise robustness over the full test split. It used eight patches, one noise draw and absolute σ. Add noise scaled to each model's latent spread. |
| **L5 · learned band-shared gate without SAM** | CRISM had **0.897 SSIM** versus L3's 0.814, but SAM-valid rose from 2.655° to 4.491° and PSNR fell from 33.95 to 32.66 dB. The IIRS latent-swap probe flagged collapse. Adding SAM in L6 improved AVIRIS and CRISM by +2.19/+1.30 dB and lowered SAM-valid by 0.78°/1.73°. | Keep L5 as evidence for the spectral-fidelity guardrail and retain the SAM term in the first new fusion runs. |
| **L6 · learned band-shared gate + fixed SAM** | AVIRIS was numerically close to L3 at **35.81 vs 35.83 dB** and 1.633° vs 1.632° SAM-valid. CRISM reached **0.872 vs 0.814 SSIM** at 33.96 vs 33.95 dB, with a 0.105° angle cost and a seed-dependent PSNR ranking. On IIRS, the full-budget L6 seed 69 still trailed the same L3 seed in PSNR, 37.70 vs 40.29 dB. | L6 motivates testing band sharing on a contextual gate. The next gate should test whether spatial context plus smooth wavelength-group weights can retain L6's CRISM SSIM gain while preserving L3's spectral fidelity. AVIRIS L6 had no paired probe statistics in the grid. |
| **L7 · PCTF** | CRISM SAM-valid was **2.609° vs 2.655°** for L3. The clean PSNR cost was 4.82 dB and SSIM fell from 0.814 to 0.594. The original raw-SAM constraint was infeasible on CRISM. | Use the corrected version as a targeted constraint ablation if complete remote results are available. Hold the gate fixed, compare with L6's fixed SAM objective, and check the attainable SAM–PSNR trade-off and the actual constraint violation. |
| **L8 · uncertainty-aware PCTF** | On the σ = 0.5 probe, AVIRIS and CRISM scored 23.56 and 20.34 dB versus L3's 20.84 and 18.49 dB. L4 scored higher on both, and L8's clean CRISM PSNR was 25.92 vs 33.95 dB for L3. The latent decode path also lacks the posterior variance used by ordinary reconstruction. | Test reliability features in the new gate ahead of reviving the adaptive constraint. A corrected L8 comparison needs the same inference-time information as its counterparts. |

**First comparison on the 24 GB GPU.** Evaluate the existing L3 checkpoints and new modules on the same clean, full latent-noise and hole-only protocols. Compare the joint model with the L3 corruption-training control to measure gains beyond augmentation. Treat any historical result from the eight-patch probe as a lead until it repeats on paired held-out scenes. Record both absolute corrupted scores and the same-path clean-relative drop. [Fusion grid and its statistical caveats](docs/results_2026-11-18_pctf_grid.md#47-the-gate-change-exp-3-vs-vae-our-nl-the-papers-prism-architecture) · [Corrected fusion audit](docs/results_2026-11-18_pctf_grid.md#6-code-and-evaluation-setup-audit-added-2026-11-20)

## Five architecture changes to test

### 1. Mask-conditioned spatial-to-spectral completion

**Build first for AVIRIS and CRISM.** Pass a binary observation mask into the L3 spatial stem and gate. Decode a compact spatial feature map at full patch resolution, then use a small convolutional head to predict the missing pixel's spectral latent. At a fully missing pixel the spectral decoder consumes this predicted code. At an observed pixel it consumes the encoded spectrum. For partial band gaps, blend the codes using the observed-band fraction as a conditioning feature, and pass the band mask to the spectral encoder.

Train on clean targets with loss averaged separately over observed and missing valid pixels. Start with random masks at 5–30%, then add contiguous holes, missing lines and band gaps. Compare mask conditioning alone with mask conditioning plus spectral-code prediction, using the existing 3D baseline scores as reference. The primary readout is **hole-only PSNR and SAM-valid**, split by distance from the nearest observed pixel. Also check whole-cube SSIM and mineral-feature error inside holes. Use this as a restoration path when the decoder receives the observed cube or a mask at inference. [PRISM branches](modules/vae_our.py#L155) · [Partial convolution for irregular holes](https://openaccess.thecvf.com/content_ECCV_2018/papers/Guilin_Liu_Image_Inpainting_for_ECCV_2018_paper.pdf)

### 2. Noise-conditioned residual adapters on both latents

**Build in parallel with completion.** Add a zero-output-initialized residual block on the 8×8 spatial latent and a pointwise MLP on the full-resolution spectral latent. Start with two small layers per adapter. Standardize channels using training posterior-mean statistics and condition each adapter on its corruption level. Undo the standardization before decoding. Keep the encoder, decoder and gate frozen for the first pass, and cache clean training latents on the remote machine.

Fit clean and noisy codes together, with an output reconstruction and SAM-valid objective plus an identity term at σ = 0. Test spatial-only noise, spectral-only noise and both, so the experiment identifies where later fine-tuning is useful. Compare supplied σ with a blind version or an estimated σ before making a deployment claim. Promote an adapter that raises **absolute PSNR at σ = 0.3–1.0** and lowers SAM-valid without degrading clean spectra. If it plateaus, unfreeze the last decoder block of the stream that remains sensitive. [Latent encode and decode interfaces](modules/vae_our.py#L235)

### 3. Reliability-aware spectral–spatial fusion

**Build after the two branch changes.** Keep the spatial context of L3's gate. Replace independent per-band routing with a spatially contextual gate that emits one whole-spectrum weight plus a few smoothly varying wavelength-group corrections. Feed it the observation mask, noise level where available, and compact features for branch disagreement and local context. First test the conditioning as a zero-initialized residual on the existing L3 gate. For the restricted wavelength-group gate, initialize from a fit to L3's gate outputs on clean training patches.

Compare the original gate, a contextual whole-spectrum gate and a contextual wavelength-group gate under the same loss. On a validation subset, compute the best convex blend of the two branches using the target as a diagnostic. A large gap to that blend supports further gate work. A small gap with high errors points to the branches. Target **better SAM-valid and SID without giving up PSNR, SSIM or Q2ⁿ**. Measure whether gate weights shift toward the spatial stream in holes and retain spectral features around absorption bands. [L3 gate](modules/vae_our.py#L56) · [Fusion study](docs/results_2026-11-18_pctf_grid.md)

### 4. A two-scale spatial latent with lightweight spatio-spectral blocks

**Build if hole interiors or spatial detail remain weak.** Keep the L3 3×3 stem. Add a compact factorized block that mixes neighbouring bands and then spatial features. Put context blocks at reduced resolution. Split the spatial code between a coarse 8×8 map and a detail 16×16 map. Decode through two scale-specific heads and fuse their features before the spatial output projection. Start with convolutions or dilation. Try local attention only after profiling the convolutional version.

Make the first comparison at the original latent-element count. Keep the spectral code at 3 channels for IIRS and 5 for AVIRIS/CRISM. Split IIRS's spatial budget into 32 coarse channels and 8 detail channels, and AVIRIS/CRISM's into 64 coarse and 16 detail channels. This gives the same 4,096 or 8,192 spatial latent elements as L3. Compare a two-scale head alone with the same head plus the factorized block. Target **clean PSNR, boundary SSIM/SCC, Q2ⁿ and large-hole fidelity**. If compression is negotiable, test the best model again at 1.25× and 1.5× the original latent budget. This gives a quality-first result and a rate–quality curve. Measure actual bitrate after quantization for transmission. [Spatial backbone](modules/vae_our_variants.py#L30) · [Dataset latent budgets](utils/hyperparam_configs/hyperparam-config-CRIMS.yaml#L58)

### 5. A wavelength-aware spectral decoder with separate continuum and absorption heads

**Build for physical fidelity on AVIRIS and CRISM.** Decode the same spectral latent into a smooth continuum and a small wavelength-local residual. Use a low-order spline or learned smooth basis for the continuum, and compact 1D convolutions with wavelength coordinates for the residual. Give the residual head an identity-preserving start by testing it as a zero-initialized correction to a frozen L3 decoder first. Then compare with the full split decoder at the same latent budget. Use valid bands and compute derivatives with their true wavelength spacing.

Start from the existing reflectance loss and SAM. Add a small wavelength-derivative or continuum-removed band-depth term in separate arms. Compare against L3 on **SAM-valid, SID, per-band RMSE, continuum level, absorption depth and centre error**. For CRISM, also compare mineral summary-product maps and false positives on background pixels. This catches cases where better PSNR comes from smoothing away a narrow, scientifically important absorption. [Current spectral branch](modules/SpectralBranch.py#L82) · [CRISM spectral summary products](https://doi.org/10.1002/2014JE004627)

## Single-GPU run order

1. **Start with the trained L3 checkpoints and existing baseline results.** Run branch-only diagnostics for PRISM on a fixed subset of AVIRIS and CRISM, then run experiments 1 and 2 independently from L3. Add a matched-budget L3 fine-tune on the same corruption, with no new modules, to measure how much improvement comes from the architecture versus the new training data. Split clean, latent corruption and input corruption into explicit evaluation cases. Latent adapters act after encoding. Input denoising needs noisy-input-to-clean training.
2. **Use a common memory budget.** Keep 64×64 patches. Start at microbatch 1, 2 or 4 with BF16 when supported, FP32 for angular and wavelength reductions, and gradient accumulation for matched effective batch sizes. Measure peak reserved memory with the actual loss and optimizer step. Aim for 20–21 GB on a 24 GB card. Cache latents on disk for frozen adapters and checkpoint activations for larger variants. Estimate wall time from a short real-data pilot. [Repo GPU profiler](utils/find_max_batch.py#L209)
3. **Combine only the modules that help.** Run L3, each winning module alone, and their combination. Add experiment 3 to the winning branches, then trial 4 and 5 against that base one at a time. Use matched training steps and enough training to get past the IIRS plateau observed in the fusion study. Confirm the combination on IIRS and use at least three training seeds for final results.
4. **Require clean and scientific fidelity alongside recovery.** As initial promotion targets, aim for at least +2 dB at latent σ = 0.5 or +3 dB on missing pixels, relative to L3 evaluated with the same protocol. Allow at most 0.25 dB clean PSNR loss and check for SAM-valid, absorption-depth and false-positive regressions. These are suggested screening thresholds. For final comparisons use identical corruption draws and a held-out split grouped by acquisition where feasible, report uncertainty by scene and seed, and show missing-only, observed-only and whole-cube results separately. Measure latent interpolation endpoint fidelity and path length before interpreting smoothness as physically meaningful.

## How to decide whether a variant improves PRISM overall

Use **one scorecard per variant against PRISM L3**. Keep the published baseline table for context. For an architecture claim, use a matched L3 control trained with the same corruption data, fine-tuning budget, and checkpoint selection rule. A frozen original L3 checkpoint can also show the total improvement over the previously published system. Select checkpoints and any operating thresholds on validation data, then evaluate the fixed models on the same held-out scenes, training seed IDs, and corruption draws. Track inference mode, normalization, metric aggregation, and achieved bitrate. Select the final design on validation before running that design and its control on the locked test set.

| Scorecard section | Primary comparisons | Additional results to report |
|---|---|---|
| Clean reconstruction | PSNR and SAM-valid on the same clean test cubes | SSIM, SID, SCC, Q2ⁿ, and error by wavelength. Report MSE alongside PSNR and treat them as one error family for judging wins. |
| Latent noise | Absolute PSNR and SAM-valid at each of the six σ levels. Use σ = 0 on the same posterior-mean decode path for clean-relative drops. | Mean across the six fixed severities and the worst severity, alongside spatial-only and spectral-only corruption diagnostics. |
| Missing pixels | PSNR and SAM-valid on the missing valid pixels, on paired masks. Use 10% random dropout and one structured mask as first comparisons. | Observed-only and whole-cube metrics. Report contiguous holes and missing lines by mask size or missing fraction. |
| Scientific interpretation | Absorption-depth and centre error for preselected features in the sensor's valid wavelength range | CRISM summary-product map agreement, background false positives, and IIRS/AVIRIS features where reference bands are available. Report interpolation endpoint accuracy and path length if making a latent-geometry claim. |
| Practical cost | Peak VRAM, inference time and latent bitrate or size | Flag any use of the observed cube, mask, or noise level at inference, and account for transmitted side information when applicable. |

Store one row per **dataset × condition × metric × variant** with L3 value, variant value, paired delta, interval, number of scenes, matched checkpoint seeds, and verdict. Define the signed delta so positive always means better. For PSNR use `variant − L3`, and for SAM-valid use `L3 − variant`. Pair within scene and seed, and bootstrap scenes as blocks for an interval when there are enough independent scenes. Show individual seed deltas alongside it. Use the same scene weighting for L3 and the variant. With limited scenes or interrupted seeds, keep the result provisional and show the available pairs.

Set a practical margin per primary metric on validation before viewing test results. For a margin of ±0.25 dB, a paired interval entirely above +0.25 is **improved**, entirely below −0.25 is **regressed**, and entirely within the band is **practically unchanged**. An interval crossing a decision boundary is **inconclusive**. A missing matched result is **unavailable**. For example, +2.4 dB at σ = 0.5 with an interval of [+1.1, +3.6] is an improvement, while a clean change of −0.5 dB with [−0.7, −0.3] is a regression. That variant has a documented trade-off.

For a **general-purpose PRISM upgrade**, require that clean PSNR and SAM-valid, observed-pixel fidelity, and preselected scientific metrics meet their non-regression margins on each target dataset. Require a meaningful improvement on at least one of the two recovery tasks and evidence that the other stays within its margins. To claim **both recovery tasks improved**, require a meaningful gain in each. Judge the combined model against the matched L3 control and both standalone modules. If neither candidate meets the overall rule, report the trade-offs per dataset and retain the candidates that solve distinct tasks. Evaluate input denoising separately if included in the deployment claim.

## Remote training interrupted by a broken pipe

Both observed tracebacks end at the same failed write. One occurs during `tqdm.set_postfix()` and the other in `tqdm.close()`. The remote output stream's reader was already gone when the progress bar tried to write. W&B wraps that write, so its frame appears in the traceback. The traces identify the failed write but do not identify which process closed the pipe. Check the earliest failure and job exit status around that timestamp, plus SSH or scheduler logs, available disk space, and any `tee` or log collector errors.

The [experiment runner](scripts/run_exp.sh) now writes to a file directly, and the [retraining runner](scripts/retrain.sh) writes its unattended stages directly to files. [Training](train/train.py) disables progress bars whenever stdout is redirected. The unattended runners disable W&B console capture by default while retaining scalar tracking if W&B is enabled. A detached launch from the remote repository can use:

```bash
mkdir -p logs
nohup bash scripts/run_exp.sh > "logs/run_exp_launch_$(date +%Y%m%d-%H%M%S).log" 2>&1 < /dev/null &
```

The launch log prints the main experiment log path. Use a separate `tail -f` session to monitor it. If resuming only the retraining stage of that launcher, use the same stage arguments and the same checkpoint and results directories. Leave `--overwrite` off so `scripts/retrain.sh` skips completed cells with a `.done` marker. An interrupted cell may have an earlier best checkpoint because saving happens after validation. Treat it as partial evidence and rerun unfinished cells for the planned comparison. The current retraining launcher starts those cells from training rather than restoring the interrupted epoch.

## Remote 24 GB architecture grid

The [recovery launcher](scripts/run_prism_recovery.sh) runs **54 evaluation cells** sequentially on one GPU. It reuses six existing L3 checkpoints and trains 48 new cells across eight new arms × IIRS, AVIRIS and CRISM × seeds 67 and 69. It uses the same training entry point and Telegram run notifier as `retrain.sh`. The new grids use their own directories and retain individual training and evaluation logs.

| Model ID | What changes and what to look for |
|---|---|
| `vae-our-nl` | Existing L3 best-SAM reference. It uses a learned spatially contextual per-band gate and a fixed SAM penalty. |
| `prism-corruption-control` | L3 modules with both mask and latent-noise augmentation, including the hole loss. Isolates the extra contribution of the joint architecture relative to the same corruption curriculum. |
| `prism-mask` | Explicit mask input and a spatial-to-spectral predictor that replaces spectral codes inside holes. In training, half the batches receive pixel masks, sampled from random or rectangular masks at 5%, 10%, 20% or 30%. An extra hole-only MSE encourages actual filling. |
| `prism-adapter` | Same-seed, best-SAM L3 initialized and frozen. Trains separate blind spatial and spectral residual adapters on clean and noisy posterior means. |
| `prism-gate-shared` | A contextual 3×3 gate with one shared weight per pixel. Compare with L3 and with the contextual wavelength-group arm. |
| `prism-gate` | Same contextual gate with eight smooth spectral group corrections. Compare directly against the shared gate to measure whether band flexibility helps. These two gate-only arms train on clean inputs. |
| `prism-multiscale` | 8×8 coarse plus 16×16 detail codes and a depthwise spatial feature block. Same number of transmitted latent elements as L3. Check edges, SSIM/SCC, Q2ⁿ and recovery of larger holes. |
| `prism-continuum` | An eight-knot continuum head plus a local 1D spectral residual. Uses band order for spacing, since the packed shards do not supply a wavelength grid. Use SID, SAM-valid, band-difference error and band-gap probes to screen it. Mineral-depth and centre claims require calibrated wavelength/reference spectra. |
| `prism-joint` | Mask completion, the grouped gate and both latent adapters trained end-to-end. Compare with the single-module arms and the augmentation-only control to measure whether the gains combine. |

Every new arm uses the dataset YAML for architecture widths, latent rate, LR **1e-3**, AdamW weight decay **1e-5**, β **1e-3**, and fixed SAM weight **0.3**. The trainer keeps the 5-epoch linear warmup, cosine schedule, gradient clipping at 1, and both best-SAM and best-MSE checkpoints. The existing `5:1:1` fused/spatial/spectral reconstruction weights remain in use. The standalone adapter trains only the denoisers and uses the posterior means. Adapter and jointly corrupted training draw from `[0, 0, .01, .05, .1, .3, .5, 1]` per patch, so 25% of codes receive no added noise. Validation for checkpoint selection is clean.

The planned training budget for the new arms is **60 full epochs** with patience **60**, so all arms get through the IIRS plateau. Use `--patience 3` for the original stopping rule or `--patience 10` for the later fusion rerun rule. The default microbatch is **2**, with **16** accumulation steps on IIRS and **8** on AVIRIS/CRISM to preserve effective batches of **32/16/16**. The trainer uses BF16 on supported GPUs and FP16 otherwise. Evaluation uses batches of two. There are two loader workers and packed shards are memory-mapped. Trainable parameter count, checkpoint-selected epoch and peak reserved memory at checkpoint time go into the inference records. The pilot measures actual memory fit on the remote GPU.

### Launch

From the repository root on the remote machine, with the CUDA environment and packed `train.npy`, `valid.npy`, `test.npy` shards staged under `data/packed/{IIRS,AVIRIS,CRIMS}`. Stage the existing files as `model/<DATASET>/vae-our-nl_seed67_bestsam.pt` and `model/<DATASET>/vae-our-nl_seed69_bestsam.pt`. Use `--reference-ckpt-dir /path/to/model` if the checkpoints live elsewhere. The runner checks these files before starting training.

```bash
bash scripts/run_prism_recovery.sh --dry-run

bash scripts/run_prism_recovery.sh --datasets CRIMS --seeds 67 \
  --epochs 1 --patience 1 --limit-train 32 --limit-test 16 --probe-patches 0 \
  --no-telegram --no-wandb --out-dir results/prism_recovery_pilot

mkdir -p logs
nohup bash scripts/run_prism_recovery.sh --relative-noise \
  > "logs/prism_recovery_$(date +%Y%m%d-%H%M%S).log" 2>&1 < /dev/null &
```

The default grid evaluates absolute latent noise. The command above also evaluates scaled latent noise, using each channel's standard deviation on 64 fixed training patches. Use `--input-noise` to add a separate input-domain sweep at the same six levels. Add `--packed-root /path/to/packed` for externally staged shards or set `PY` to an explicit CUDA Python executable. If the pilot exceeds GPU memory, rerun it in a new directory with `--microbatch 1 --eval-batch 1`. This preserves the effective training batch via accumulation. The launcher holds the existing grid lock for the whole job and refuses a CPU run.

Restart with the same flags and output directory after an interruption. Trained cells with matching best-SAM checkpoints are reused. Use `--evaluate-only` with the same grid flags to retry evaluation, or `--publish-only` to rebuild and resend the bundle from cached evaluation. Use a fresh `--out-dir` when changing grid settings. Completed training sends the existing per-model START/heartbeat/final messages, with heartbeats every 10 epochs. The combined results are sent after evaluation with cell coverage and failure status.

To evaluate an already trained IIRS run first and send one ZIP per dataset before moving on, keep the original grid flags and add the sequencing options:

```bash
bash scripts/run_prism_recovery.sh --relative-noise --by-dataset --skip-training-for IIRS
```

IIRS uses completed checkpoints. AVIRIS and CRISM each train any unfinished cells, evaluate, and publish before the next dataset starts. The launcher stops at a partial stage or failed attachment. Dataset reports are saved under `results/prism_recovery/by-dataset/{IIRS,AVIRIS,CRIMS}/`. The repository uses `CRIMS` as the CRISM dataset ID. A retry can resend a previously published ZIP.

### Outputs and Telegram

- Per-checkpoint JSON in `inference/` and P1–P5 probe files in `probes/`. P1–P4 use up to 64 matched test patches, and P5 uses up to eight from that sample. `tables/` includes the existing probes verdict and paired statistics when probe files are available.
- Reconstruction tables include MSE, PSNR, raw/valid SAM, SSIM, SID, SCC, Q2ⁿ and band-difference error using deterministic posterior means. Noise tables score σ **0.01, 0.05, 0.1, 0.3, 0.5 and 1.0**, with clean σ = 0 reconstruction as the drop reference. Three paired draw seeds are used (67, 69, 1234). Missing-pixel tables score random and block masks at approximately 10%, including hole-only, observed-only and whole-cube metrics. Interpolation tables include jaggedness, path length, endpoint SAM and latent spread.
- `tables/results.md`, per-seed and summary CSVs, `paired-deltas.csv`, `paired-delta-summary.csv`, and `cell-status.csv`. The paired deltas include the reused L3 reference and the newly trained corruption control. Screening margins are **0.25 dB** and **0.002 rad** and results display both seed deltas. The full-test output uses pooled normalized MSE and a held-out test split. Use those fresh control rows to compare variants with one another.
- Telegram receives compact per-dataset tables and `prism-recovery-results.zip`, which contains the inference JSON, probe JSON, tables and run manifest. Configure `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` on the remote to upload the ZIP. Telegram's hosted Bot API accepts ZIP files up to 50 MB through [sendDocument](https://core.telegram.org/bots/api#senddocument). The existing relay carries text only. If upload fails, the bundle remains at `<out-dir>/prism-recovery-results.zip` and the runner reports the failure.

The predicted improvements are hypotheses. The full CUDA run will determine whether the gains coexist.

