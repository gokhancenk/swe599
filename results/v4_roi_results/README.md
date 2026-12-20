# V4 benchmark artifacts

This directory holds the Colab exports for all 83 clips, including the six corrected ROIs. The two full-resolution face grids stay in the local results archive. The 32-frame and 16-frame streams each had 415 detections out of 415 anchor frames. The 2D stream had 660 out of 664.

- Use the recorded scores for the published figures. The speaker bootstrap resamples saved predictions, so intervals exclude training uncertainty. Each generator comparison uses all 40 authentic controls.
- The five folds in `fusion_oof_predictions.csv` are also recorded in `data/manifest.folds.csv` for replay. Every speaker and every source URL occurs in only one validation fold.
- Local non-FFT replays matched RF and logistic regression predictions to numerical precision. MLP retraining varied by up to 0.0116 ROC-AUC. The archive does not include the frame caches needed for FFT retraining.
- The previous run used different fold assignments and some scores changed outside the six recut clips. Differences between runs cannot be attributed to ROI alone.
