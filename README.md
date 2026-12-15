# Machine Learning Project: Regression, Image and Text Classification

Our team builds, tunes, evaluates and compares machine learning models on three types of data (numerical, image and text) and wraps the saved models in a Streamlit GUI.

| Part | Data | Task | Models |
|---|---|---|---|
| A | Medical Insurance Cost | Regression (predict `charges`) | Linear Regression, KNN Regressor |
| B | Flowers Recognition | 5-class image classification | Logistic Regression, KNN, K-Means |
| C | SMS Spam Collection | Binary text classification (ham / spam) | Logistic Regression, Linear SVM |
| D | - | GUI (Streamlit) | Loads the saved models, no retraining |
| Bonus | Insurance / SANAD (Arabic) | Ensemble, from scratch, Arabic text | Voting Regressor, NumPy Linear Regression, LR + Linear SVM on Arabic |



## Repository structure

```
.
├── numerical.ipynb              # Part A: regression (+ ensemble and from-scratch bonus)
├── 01_Dataset_Investigation.ipynb   # Part B: image classification (Logistic Regression, KNN, K-Means)
├── part_c.ipynb                 # Part C: SMS spam classification
├── bonus.ipynb                  # Bonus: Arabic text classification (SANAD)
├── linear_fromscratch.py        # Bonus: Linear Regression with NumPy gradient descent
├── app.py                       # Part D: Streamlit GUI
├── requirements.txt
├── README.md
├── models/                      # Saved Part B (image) models and the Part C spam pipeline
│   ├── scaler_v10.joblib, pca_v10.joblib, lr_v10.joblib          # Logistic Regression (final)
│   ├── pca_knn10.joblib, knn_v10.joblib                          # KNN (final)
│   ├── pca_km10.joblib, kmeans_v10.joblib, kmeans_v10_mapping.joblib   # K-Means (final)
│   ├── label_encoder.joblib
│   ├── best_spam_pipeline.pkl   # Part C: TF-IDF + Linear SVM
│   └── ... earlier feature versions (v5, v6 and the first version), kept for reference
├── features/                    # Saved PCA features and labels of the first Part B version
├── linear_regression.pkl, knn_regressor.pkl, linear_scratch.pkl,
│   voting_regressor.pkl, preprocessor.pkl                         # Part A saved models
└── best_model.pkl               # Bonus: Arabic pipeline + stopword list
```

The GUI uses the **v10** image models (final version), `label_encoder.joblib`, the Part A `.pkl` files, `models/best_spam_pipeline.pkl` and `best_model.pkl`.

## Datasets

The datasets are not stored in this repository (they are large). Download them and place them as shown below. We use the **raw** datasets and do all the preprocessing ourselves.

| Part | Dataset | Download | Where to put it |
|---|---|---|---|
| A | Medical Insurance Cost (1,338 rows) | https://www.kaggle.com/datasets/mirichoi0218/insurance | `insurance.csv` in the same folder as `numerical.ipynb` |
| B | Flowers Recognition (4,317 images, 5 classes) | https://www.kaggle.com/datasets/alxmamaev/flowers-recognition | `dataset/Flowers/<class_name>/*.jpg` (see the path note below) |
| C | SMS Spam Collection (5,572 messages) | https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset | `spam.csv` in the same folder as `part_c.ipynb` |
| Bonus | SANAD Arabic news (45,500 articles, 7 classes) | https://www.kaggle.com/datasets/haithemhermessi/sanad-dataset | a folder named `archive/` next to `bonus.ipynb`, with one sub-folder per category |

**Path note for Part B.** `01_Dataset_Investigation.ipynb` reads images from `../dataset/Flowers` and writes to `../models/` and `../features/`. These paths are relative to the notebook, so the notebook must sit one level below the folder that contains `dataset/`, `models/` and `features/` (for example inside a `part_b_images/` sub-folder). If you keep it in the project root, change the three paths in its first cells.

## Installation

Python 3.13 was used (any recent Python 3 should work).

```bash
git clone <repository-link>
cd <repository-folder>
python -m venv venv
# Windows:  venv\Scripts\activate
# Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

The Arabic notebook needs the NLTK stopword list. It downloads it automatically on the first run (`nltk.download('stopwords')`), so an internet connection is needed once.

## Running the notebooks

Open each notebook with Jupyter (`jupyter notebook`) and use **Restart & Run All**. Everything uses `random_state=42`, so the splits and results are reproducible.

| Order | Notebook | Needs | Produces |
|---|---|---|---|
| 1 | `numerical.ipynb` | `insurance.csv`, `linear_fromscratch.py` | `linear_regression.pkl`, `knn_regressor.pkl`, `linear_scratch.pkl`, `voting_regressor.pkl`, `preprocessor.pkl` |
| 2 | `01_Dataset_Investigation.ipynb` | Flowers images | All files in `models/` (image models) and `features/` |
| 3 | `part_c.ipynb` | `spam.csv` | `models/best_spam_pipeline.pkl` |
| 4 | `bonus.ipynb` | `archive/` (SANAD) | `best_model.pkl` |

Notes:
- Run `numerical.ipynb` from the folder that contains `linear_fromscratch.py` (it imports it).
- Running `01_Dataset_Investigation.ipynb` again **overwrites** the saved models in `models/`. Copy the folder first if you want to keep the current ones.
- Part B tries several feature versions (v5, v6, v10) on the validation set. **v10 is the final version** used in the report and in the GUI.

## Launching the GUI

From the project folder (the one containing `app.py`):

```bash
streamlit run app.py
```

The GUI has four tabs. It only loads the saved models and never retrains.

| Tab | Input | Output |
|---|---|---|
| Part A: Insurance | age, BMI, children, sex, smoker, region | Predicted charges from Linear Regression, KNN, From-scratch Linear Regression and the Voting Regressor |
| Part B: Flowers | an uploaded flower image (jpg, jpeg, png, webp) | Predicted flower class from Logistic Regression, KNN and K-Means |
| Part C: SMS Spam | an SMS message | ham or spam (Linear SVM) |
| Bonus: Arabic News | an Arabic article | News category (Linear SVM) |

`linear_fromscratch.py` must stay next to `app.py`, because `linear_scratch.pkl` contains an instance of that class.

## Method summary

- **Splitting:** 70% train / 15% validation / 15% test, `random_state=42`. Classification splits are stratified.
- **No leakage:** scalers, encoders, PCA and TF-IDF vectorizers are fitted on the training data only.
- **Tuning:** Parts A and B tune on the validation set (k for KNN, learning rate, C and PCA size for the image models). Part C and the Arabic bonus tune C with stratified 5-fold cross-validation on the training data. The test set is used only after the choices are fixed.
- **Final models:** in Parts A and C and the Arabic bonus, the chosen models are re-fitted on train + validation before the test evaluation. In Part B the final models are trained on the training set only.
- **Part A preprocessing:** duplicate removal, one-hot encoding, StandardScaler (final dimension 11).
- **Part B preprocessing:** resize to 128 x 128, pixels divided by 255, HOG (1,764 features) + colour histograms from 6 image regions (1,152 features) = 2,916 features, StandardScaler, then PCA (661 components for Logistic Regression, 32 for KNN, 16 for K-Means).
- **Part C preprocessing:** lowercasing, HTML removal, punctuation removal (digits and the symbols $ £ € % are kept on purpose), duplicate and empty-message removal, TF-IDF with a vocabulary of 6,962 terms.
- **Arabic preprocessing:** diacritics and tatweel removal, letter normalisation, punctuation/digit/HTML removal, Arabic stopword removal, TF-IDF with 20,000 terms.

## Results (test set)

**Part A: regression** (final models trained on train + validation)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 4057.16 | 6118.39 | 0.7806 |
| KNN Regressor (k = 4) | 3446.12 | 5766.59 | 0.8051 |
| Linear Regression from scratch | 4057.16 | 6118.39 | 0.7806 |
| Voting Regressor (LR + KNN) | 3442.84 | 5599.02 | 0.8163 |

**Part B: flowers (5 classes)**

| Model | Test accuracy |
|---|---|
| Logistic Regression (C = 0.001) | 0.7052 |
| KNN (k = 15, PCA 32) | 0.5988 |
| K-Means (5 clusters, PCA 16) | 0.3272 (silhouette 0.0717) |

**Part C: SMS spam**

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Logistic Regression (C = 100) | 0.9792 | 0.9497 |
| Linear SVM (C = 10) | 0.9818 | 0.9560 |

**Bonus: Arabic news (7 classes):** Logistic Regression and Linear SVM both reach 0.9802 test accuracy.

Per-class precision, recall and F1, confusion matrices, Predicted vs Actual plots and the full discussion are in the project report.

## Bonus items

- **Ensemble:** Voting Regressor in Part A, compared with the base models on the same validation and test sets.
- **From scratch:** `linear_fromscratch.py` implements Linear Regression with NumPy gradient descent. Its results match scikit-learn exactly on both sets.
- **Arabic text:** `bonus.ipynb` repeats the Part C task on SANAD with Arabic preprocessing.

## Notes

- Saved `.pkl` / `.joblib` files can fail to load or show warnings if you use a different scikit-learn version from the one used to train them. If that happens, install the same version or re-run the notebooks to regenerate the models.
- The code in this repository was written by the team. Everyone committed their own work (see the commit history).
