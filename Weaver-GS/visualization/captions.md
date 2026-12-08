# Weaver-GS figure captions

These figures are separate artifacts; the manuscript was not modified.

## 1. Final reconstruction

Final 30k DL3DV reconstructions at matched held-out cameras, with 3, 6 and 9 input views. Standard FT + Normal (G1), DTS FT + Normal (W0), DTS + Random and Weaver-GS are compared with the same ground truth. Orange rectangles identify identical pixel crops across methods. Scenes were chosen from a GT-only overview for content diversity; the camera is the median ordered common held-out target in each case. These examples illustrate local differences rather than establish an average improvement. Three additional scenes are provided in the supplement.

Main: `01_reconstruction_comparison/reconstruction_comparison.pdf`

Supplements: `01_reconstruction_comparison/reconstruction_additional_scenes.pdf`

## 2. Matched direct repair

Matched direct repairs on four predefined validation scenes. Each comparison uses the same 6-view, 7k degraded input and target camera. The panels show the degraded image, official GSFixer weights (G0), standard fine-tuning (G1), DTS fine-tuning with Normal sampling (W0), the original Weaver-GS selector's chosen candidate, and GT. The selector chooses an intact W0 candidate; it does not fuse pixels. Crops are fixed across methods. Full-context comparisons at frames 9, 23 and 38, including severe failure cases, accompany this figure. No W5 result is included.

Main: `02_direct_repair/direct_repair_details.pdf`

Supplements: `02_direct_repair/direct_repair_full_context_1.pdf`, `02_direct_repair/direct_repair_full_context_2.pdf`, `02_direct_repair/direct_repair_full_context_3.pdf`, `02_direct_repair/direct_repair_full_context_4.pdf`

## 3. Temporal complementarity and selection

Normal, Reverse and Nonuniform candidates for exactly matched physical cameras. The teal border marks the original frozen selector's actual choice. Rows A-C deliberately show three different chosen modes; they are not a random sample of selection frequencies. For each mode, the nearest eligible target to predeclared sequence positions 10, 23 and 38 was used. The plots below show the actual source-photograph index at all 49 input positions, with the displayed cameras marked. They depict temporal order, not a spatial camera path. All candidates remain unmodified whole frames. An indoor example is supplied separately.

Main: `03_temporal_selection/temporal_selection.pdf`

Supplements: `03_temporal_selection/temporal_selection_indoor.pdf`

## 4. Selector effectiveness

Image selection on 8,883 exact-GT targets from the original 21 validation scenes, covering 3/6/9 views and 7k/17k/27k stages. These scenes were used for model selection and are not an independent test set. The upper panels show scene-equal paired gains over the exact uniform-random expectation; bars are 95% scene-bootstrap intervals. The lower panels show the fraction of random-to-oracle composite-regret headroom recovered. The official-E oracle chooses one candidate and reports all metrics from that same image; it is an image-selection reference, not a 3D upper bound. PR-IQA uses the disclosed raw full-map mean for 495 zero-overlap candidate evaluations. Per-view/stage quality and Top-1 under the original training target are provided separately.

Main: `04_selector_effectiveness/selector_effectiveness.pdf`

Supplements: `04_selector_effectiveness/selector_breakdown.pdf`, `04_selector_effectiveness/selector_training_target_top1.pdf`

## 5. Scene-level gains and losses

Official-protocol 30k reconstruction gains for all 28 DL3DV test scenes, compared with DTS FT + Normal and DTS + Random. Each dot is a paired scene; the horizontal coordinate is the PSNR gain and the vertical coordinate is the LPIPS reduction. The upper-right quadrant improves both. Teal diamonds show scene-equal means with marginal 95% scene-bootstrap intervals. Negative cases are retained. Mip-NeRF 360 and NeRFBusters are shown in a separate supplement with their own scene counts and scales; datasets are not pooled. Full per-scene values are also supplied as heatmaps and CSV tables.

Main: `05_scene_gain_distribution/scene_gains_main.pdf`

Supplements: `05_scene_gain_distribution/scene_gains_ood.pdf`, `05_scene_gain_distribution/all_scene_gains_vs_normal.pdf`, `05_scene_gain_distribution/all_scene_gains_vs_random.pdf`

## Additional caption notes

The Top-1 supplement uses the frozen original training-E optimum as its target. The displayed official-E oracle is not defined by that target, so its Top-1 is 96.0%, not 100%. The separate Oracle_TrainingE row in the source CSV has 100% Top-1.

The OOD gain plot reports Mip-NeRF 360 (9 scenes) and NeRFBusters (12 scenes) separately. All paired 3/6/9-view rows are complete. The heatmaps list every DL3DV scene in lexicographic hash order; the CSV supplies full scene identifiers.

All image selection examples use the original frozen selector, SHA256 47cdb9a938f87fb2f764a80cf554bd3c39ac64e7362a9a91357cda330107bd61. All original image pixels, crops, source-frame mappings and SHA256 fingerprints are recorded in the accompanying manifests.
