# Frozen method and experiment protocol

## Formal method

The deployed method uses the original frozen frame scorer (`models/frame_scorer.json`).
The descriptor concatenates five 768-dimensional DINOv2 ViT-B/14 CLS blocks and eight camera/sequence scalars. The head is 3848–128–32–1 with GELU and 496,833 trainable parameters. Normalization is fitted on the 91 training scenes; the 21 validation scenes are disjoint from the 28 reconstruction test scenes.

Scorer fitting uses the original weighted pairwise logistic objective. Contradictory RGB/LPIPS preferences receive zero weight. Training-only standard deviations set the two error scales. AdamW: learning rate 1e-3, weight decay 1e-4, batch 512, gradient clipping 5, seed 20261106; maximum 200 epochs, patience 20. The actual run stopped after 21 epochs and deployed the validation-loss checkpoint from epoch 1. This package preserves that model, not a newly fitted replacement.

G1 and W0 both train LoRA from the same fresh initialization for 1,000 updates: four conditions and two versions per condition, 4,000 conditions / 8,000 video versions. Rank/scale 32, AdamW lr 1e-5 and weight decay .01, seed 20261023. G1 uses independently noised Normal pairs; W0 uses Normal plus alternating Reverse/Nonuniform. Backbone and original official weights stay frozen.

Generation uses 49 frames, 50 DDIM steps, seed 43, resolution 720×480. For virtual trajectories, Nonuniform samples 25 original target cameras plus 24 interpolated context cameras. Context-only virtual cameras are never assigned fabricated GT labels. A native junction can contain the same physical camera at frame positions 15 and 16 (zero-based); occurrence identity disambiguates only this admitted pair while preserving all 49 frames.

Random and Weaver-GS consume the same fixed W0 reference candidate pool at 7k/17k/27k. They choose complete original frames and start independent optimizations from the same 7k parent. Their choices do not feed back into the reference pool. Normal baselines generate from their own optimization trajectories. The 6-view FixedPool_Normal control removes this pool difference. Random seed controls change only selection seeds 44/45; diffusion and optimizer seeds stay fixed.

Every formal reconstruction uses 30,000 native updates and the frozen real/pseudo loss. Geometry, camera identity, initialization, optimizer, held-out GT and resolutions are checked through manifests. Source changes in the handoff are path anonymization and removal of unused dispatch entry points, not changes to these calculations.

## Preprocessing and approved exceptions

Use `configs/cameras/` for the preparation snapshot and apply `configs/approved_sources/` plus `provenance/protocol_amendments/` as the later approved source declarations. DL3DV camera/image repairs use the same official dataset revision `9684e8382278c5e18173c1e72bd246daf2874539`, preserving camera IDs and selected splits.

NeRFBusters preserves full image orientation, with no 90-degree rotation. RGB, GT and camera intrinsics use the approved common full-frame bilinear/half-pixel resize to 720×480. This is a new OOD adaptation; do not claim the GSFixer paper evaluated NeRFBusters under this protocol. The approved `pikachu` 3-view exception uses 893 geometrically valid initial points instead of the usual minimum 1,000; both methods share that initialization. All other admission thresholds remain unchanged. See `code/campaign/pikachu_admission_exception.py`.

## Metrics and interpretation

Formal PSNR/SSIM/LPIPS use `gsfixer_public_png_vgg01_19e02169_v1`: saved RGB PNGs, official PSNR and SSIM, VGG LPIPS v0.1 on the official 0…1 input convention, FP32/TF32 disabled, no implicit crop, resize or mask. Average images within each scene, then scenes equally. Report dataset/view separately. Published paper baselines use their published protocols and are not silently substituted for locally reproduced controls.

The image-selection diagnosis uses 21 validation scenes (8,883 exact-GT targets), not an independent test set. Random is the exact uniform expectation over available candidates. The official-E oracle selects one candidate using fixed training scales, then reports that candidate's metrics; it is not a 3D reconstruction upper bound. Original training-E Top-1 and official-E regret are different targets. PR-IQA has 495 zero-overlap candidate evaluations using raw learned full-map mean, disclosed in the figure captions.

The five offline ablations and four-scene development studies retain their original diagnostic/evaluation conventions. They are labelled separately and must not be merged with official reconstruction scores.
