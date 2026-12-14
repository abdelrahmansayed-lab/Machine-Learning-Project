# part B: Flowers Recognition - Report Notes

## 1. Dataset information

- Source: Flowers Recognition [Kaggle](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition?hl=en-US)
- Total images: 4317
- Classes(5):
        daisy:764 images
        dandelion:1052 images
        rose:784 images
        sunflower:733 images
        tulip:984 images
- Original image sizes: Different Image sizes:  386,
        Most common sizes:  [((320, 240), 604), ((500, 333), 599),
        ((240, 159), 378), ((320, 213), 322), ((240, 240), 219)]
- Image modes:  Counter({'RGB': 4317})
- Corrupted images: 0
- Split: Train 3021 / Val 648 / Test 648 (stratified, random_state=42)
- Train (3021): 'dandelion': 736, 'tulip': 688, 'rose': 549, 'daisy': 535, 'sunflower': 513
- Validation (648): 'dandelion': 158, 'tulip': 148, 'rose': 118,
        'daisy': 114, 'sunflower': 110
- Test (648): 'dandelion': 158, 'tulip': 148, 'rose': 117, 'daisy': 115, 'sunflower': 110
- No overlap
- Labels encoded with LabelEncoder: daisy=0, dandelion=1, rose=2, sunflower=3, tulip=4

## 2.Preprocessing and features

- Images converted to RGB, resized to 64x64 (original: 386 different sizes), pixel values normalized to [0, 1] by dividing by 255
- Features per image before extraction: 64 x 64 x 3 = 12,288
- Feature 1: Color Histogram, 8 bins per channel x 3 channels (R, G, B) = 24 features, normalized so each image's histogram sums to 1
- Features combined: HOG (1764) + Color Histogram (24) = 1788 features
- StandardScaler fitted on train only, then applied to val and test
- Saved: PCA features (.npy), scaler, PCA and LabelEncoder (.joblib) for reuse in the GUI


## 3.Models and hyperparameters

### Logistic Regression

- Hyperparameter tuned: C in [0.0001, 0.001, 0.01, 0.1, 1, 10] (validation set)
- Best on val so far: C=0.0001 (val acc 0.4244, train 0.4975)
- Observation: larger C -> train acc up (0.68), val acc down (0.38) = overfitting
- Second round of tuning: C in [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
- Final C = 0.0001 (val acc 0.4244, train acc 0.4975)
- Smaller C -> underfitting, larger C -> overfitting
- Final model trained on train set with C=0.0001, saved to models/logistic_regression.joblib

### KNN

- Hyperparameter tuned: k in [1, 3, 5, 7, 9, 11, 15, 21, 31] (validation set, odd values to reduce ties)
- Best k = 7 (val acc 0.3179, train acc 0.4899)
- k=1 gives train acc 1.0 (memorization) but val 0.3102
- Val acc ranges only 0.28-0.32 for all k: k has a small effect
- KNN weaker than Logistic Regression (0.318 vs 0.424 val acc): distance-based method suffers in high dimensions (486 features) and background colors confuse distances
- Final model trained with k=7, saved to models/knn.joblib

### K-Means

- n_clusters=5, n_init=10, random_state=42, fitted on train (PCA features) without labels
- Cluster sizes (train): [545, 298, 410, 545, 1223] -> unbalanced, unlike the real classes
- Cluster-to-label mapping (from train labels): 0->tulip, 1->daisy, 2->dandelion, 3->sunflower, 4->dandelion
- Rose has no cluster mapped to it; clusters 2 and 4 both map to dandelion
- Cluster 4 (1223 images) is a mix of all classes (about 202-273 per class) -> no class structure
- K-Means accuracy: train 0.3118, val 0.2978
- K-Means groups by overall feature similarity (background color, lighting), not flower type, because it never sees labels
- Silhouette score: train 0.0141, val 0.0196 (close to 0 -> overlapping clusters, no clear structure)
- K-Means is unsupervised: it never sees labels, it only groups by feature similarity, while LR and KNN learn from labeled data. This is why its accuracy (0.30 val) is the lowest.
- Sanity check found a bug: X_test_feat was a copy of X_val_feat (wrong variable in the feature-merging cell). Fixed, scaler/PCA re-run (fit on train only), models unchanged, test features re-saved.

## 4. Results on test set

- LR (C=0.0001): acc 0.4136 | daisy P/R/F1 0.41/0.28/0.33 | dandelion 0.42/0.59/0.49 | rose 0.42/0.27/0.33 | sunflower 0.45/0.31/0.37 | tulip 0.40/0.52/0.45
- KNN (k=7): acc 0.3333 | daisy 0.30/0.25/0.27 | dandelion 0.42/0.32/0.37 | rose 0.27/0.06/0.10 | sunflower 0.32/0.37/0.35 | tulip 0.32/0.59/0.42
- K-Means: acc 0.2886, Silhouette(test) 0.0137, no cluster mapped to rose
- Confusion matrices saved as images

## 5. Comparison

- LR > KNN > K-Means. Val and test are close (no overfitting to val).
- KNN: curse of dimensionality (486 features), biased toward tulip, rose recall 0.06
- LR: rose confused with dandelion/tulip; daisy spread across classes
- K-Means: unsupervised, groups by background/lighting not flower type; rose never predicted
- Weak features (HOG + color histogram on 64x64) limit all models

## Improvement round (decided on validation only; test was seen once as baseline)

- Replaced RGB histogram (24) with HSV histogram (16 bins x 3 = 48): HOG 1764 + HSV 48 = 1812 features, PCA -> 498
- LR val acc: 0.4244 -> 0.4568 (C=0.0001)
- HOG on 128x128 (pixels_per_cell=16x16, 1764 features) + HSV hist (48) = 1812 features, PCA -> 459
- LR val acc: 0.4568 -> 0.5077 (C=0.001). Best C was at the edge of the grid, so the grid was extended.
- Final LR: C=0.001 (val 0.5077, train 0.6630); grid [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
- Final KNN: k=5 (val 0.3750, train 0.5369); k tuned again on new features
- Final features: HOG (128x128, 16x16 cells) 1764 + HSV hist 48 = 1812 -> PCA 459 (95% variance)

- Tried HOG 8x8 cells (8100) + HSV + HS joint hist = 8212 features -> PCA 1444: val 0.4907 (train 0.99). Worse than HOG 16x16 (0.5077): more dimensions overfit; HOG dominates color features. Kept HOG 16x16 + HSV (v3).

- v5: HOG(128, 16x16) 1764 + HSV 48 + HS joint hist 64 = 1876 features. PCA 0.95 -> 483 dims: val 0.5340-0.5463 over C in [3e-4, 1e-3, 3e-3]; PCA 0.90 -> 348 dims: 0.5478; PCA 0.85 -> 265 dims: 0.5370.
- Differences between PCA settings are within validation noise (~±2% for 648 samples). Chose PCA 0.95 (483 dims), C=0.001.
- Joint H-S histogram gave the biggest gain after the HSV switch (+3 points): hue and saturation together describe flower color better than separate channels.

- v6: v5 + center-crop (50%) HS joint histogram (64) = 1940 features -> PCA 0.95 -> 501 dims. LR val: C=3e-4 0.5571, C=1e-3 0.5679, C=3e-3 0.5556. Improvement vs v5 (0.5340 at C=1e-3) of ~+3 points; idea: reduce background influence by describing color of the central region. Adopted v6 (met the pre-set rule: val > 0.555).
- Final LR config: C=0.001. This is the last feature experiment; no further tuning on val.

- KNN on v6 (PCA 501 dims): k in [3,5,7,9,11,15], val 0.378-0.407 (fluctuates within noise, no clear trend). Chose k=9 (val 0.4012, less noise-sensitive than k=3).
- Final v6 models (trained on train only): LR C=0.001 (val 0.5679), KNN k=9 (val 0.4012), K-Means 5 clusters (val 0.3133, silhouette train 0.0184)
- K-Means mapping v6: 0->dandelion, 1->sunflower, 2->daisy, 3->tulip, 4->rose (each class has a cluster, unlike the first version)
- Cluster sizes (train): [513, 569, 291, 520, 1128]
- Saved to models/: scaler_v6, pca_v6, lr_v6, knn_v6, kmeans_v6, kmeans_v6_mapping

- v7: v6 + LBP histogram (uniform, P=8, R=1, 2x2 grid = 40 features) = 1980 features -> PCA 509. LR val: C=3e-4 0.5741, C=1e-3 0.5710, C=3e-3 0.5525 (v6 best: 0.5679). Gain within validation noise (~±2%) and train acc rose (overfitting) -> LBP rejected. Reason: flower species differ mainly in color and shape, not texture; HOG already captures edges.

- v8: v6 + color moments (mean/std/skew of HSV, full image + center = 18 features) = 1958 features -> PCA 506. LR val: C=3e-4 0.5849, C=1e-3 0.5787, C=3e-3 0.5772 (v6 best 0.5679). Gain ~+1.7 pts, below the +2 pt threshold and within validation noise; train acc rose (overfitting). Not adopted.
- Note: skewness gave NaN for constant channels (std=0); fixed with nan_to_num (skew=0).

## 4. Final test results (v6, evaluated once after freezing all choices)

- Features: HOG(128x128, 16x16 cells, 1764) + HSV hist (48) + HS joint hist (64) + center-crop HS joint hist (64) = 1940 -> StandardScaler -> PCA 0.95 -> 501 dims
- LR (C=0.001): test acc 0.6065 | daisy P/R/F1 0.55/0.44/0.49 | dandelion 0.61/0.71/0.66 | rose 0.61/0.56/0.58 | sunflower 0.62/0.66/0.64 | tulip 0.63/0.61/0.62
- KNN (k=9): test acc 0.3688 | daisy 0.27/0.20/0.23 | dandelion 0.44/0.34/0.38 | rose 0.38/0.13/0.19 | sunflower 0.35/0.39/0.37 | tulip 0.37/0.71/0.49
- K-Means (5 clusters): test acc 0.2978, silhouette(test) 0.0188
- Baseline (first features: HOG 64x64 + RGB hist): LR 0.4136, KNN 0.3333, K-Means 0.2886

## 5. Comparison and discussion

- LR >> KNN > K-Means. LR test (0.607) is close to val (0.568): no overfitting to validation.
- LR errors: daisy->dandelion (32), rose->tulip (22).
- KNN predicts tulip for most classes; rose recall 0.13 (distance-based, 501 dims).
- K-Means unsupervised: clusters reflect color/lighting, not species; silhouette ~0.02.
- Biggest gains came from better color features (RGB->HSV, joint H-S histogram, center-crop) and 128x128 HOG; finer HOG (8x8 cells) overfit and was rejected.

===========================================================================================

## Improve

- KNN with smaller PCA (fit on train only, applied on scaled v6 features): PCA dim in [16, 32, 64, 128] x k in [5, 9, 15]. Val: 16->0.4583, 32->0.4599, 64->0.4506, 128->0.4367 (vs 0.4012 with 501 dims). Chosen: PCA=32, k=9. Lower dimensions make distances more meaningful (curse of dimensionality).
- K-Means with smaller PCA (val acc / silhouette): all feats PCA 8: 0.3179/0.1716, 16: 0.3194/0.1167, 32: 0.3210/0.0776, 64: 0.3241/0.0513; color-only PCA 8: 0.3071/0.1514, 16: 0.3194/0.0925, 32: 0.3102/0.0548 (baseline PCA 501: 0.3133/0.018). Accuracy unchanged (~0.31-0.32); silhouette rises as dimension falls. K-Means finds clusters of overall color/lighting/background, not flower species, because it never sees labels. Chosen: all feats, PCA=16.
- v10: HOG (1764, 128x128, 16x16 cells) + region color features (6 regions: full, center, 4 quadrants; each = joint Hue(18)xSat(8) + LAB 3x16 hist, sqrt-normalized = 192 x 6 = 1152) = 2916 features -> StandardScaler -> PCA 0.95 -> 661 dims. LR val: C=3e-4 0.6605, C=1e-3 0.6667, C=3e-3 0.6451 (v6 best 0.5679, +10 pts). Adopted. Gains come from spatial color information (regions), LAB color space and sqrt (Hellinger) normalization, as in the instructor's reference notebook.
- KNN on v10 (scaled features, PCA fit on train): PCA 16: 0.546/0.556/0.563, PCA 32: 0.590/0.607/0.622, PCA 64: 0.588/0.603/0.600 (k=5/9/15). Chosen PCA=32, k=15 (val 0.6219; v6 KNN was 0.4599).
- K-Means on v10: PCA 8: 0.3287 (sil 0.122), PCA 16: 0.3503 (sil 0.078), PCA 32: 0.3472 (sil 0.049). Chosen PCA=16 (val 0.3503).
- Final v10 models (train only): LR C=0.001 on PCA(0.95)=661 dims (val 0.6667); KNN k=15 on PCA 32 (val 0.6219); K-Means 5 clusters on PCA 16 (val 0.3503).
- Saved to models/: scaler_v10, pca_v10, lr_v10, pca_knn10, knn_v10, pca_km10, kmeans_v10, kmeans_v10_mapping.
- v11: v10 + region LBP (uniform, P=8, R=1, sqrt, 6 regions = 60 features) = 2976 features -> PCA 668. LR val: C=3e-4 0.6667, C=1e-3 0.6620, C=3e-3 0.6512 (v10 best 0.6667). No gain; train acc rose (more overfitting). Not adopted. LBP did not help either on the whole image (v7) or on regions (v11): HOG and color histograms already capture most of the useful information.

## Final test results (v10; test seen twice: v6 first, then v10 after val-based improvements)

- LR: test 0.7037 | daisy P/R/F1 0.61/0.59/0.60 | dandelion 0.73/0.77/0.75 | rose 0.69/0.68/0.68 | sunflower 0.74/0.80/0.77 | tulip 0.72/0.67/0.69
- KNN: test 0.5972 | daisy 0.51/0.53/0.52 | dandelion 0.66/0.55/0.60 | rose 0.59/0.55/0.57 | sunflower 0.53/0.77/0.63 | tulip 0.70/0.61/0.65
- K-Means: test 0.3287, silhouette(test) 0.0710
- Baseline v6: LR 0.6065, KNN 0.3688, K-Means 0.2978
- Main confusions: daisy->dandelion, rose<->tulip