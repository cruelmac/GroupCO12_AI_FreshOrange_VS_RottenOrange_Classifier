# Orange Freshness Classifier

A Streamlit web app that classifies an orange image as fresh or rotten using a fine-tuned MobileNetV2 model trained with TensorFlow.

---

## How the score works

The model outputs a freshness score between 0 and 1:

- Close to **1** — fresh orange
- Close to **0** — rotten orange

---

## Model

| Detail | Value |
|---|---|
| Architecture | MobileNetV2 (Transfer Learning, feature extraction) |
| Input size | 224 x 224 RGB |
| Output | Softmax over 2 classes: `orange`, `rottenoranges` |
| Best checkpoint | `tl_feature_extraction_best.keras` |

### Test set performance

| Metric | Score |
|---|---|
| Accuracy | 96.47% |
| Precision | 96.37% |
| Recall | 96.47% |
| F1-Score | 96.38% |


### Classification report

```
              precision    recall  f1-score   support

      orange     0.9732    0.9872    0.9801      1324
rottenoranges     0.8931    0.7978    0.8427       178

    accuracy                         0.9647      1502
   macro avg     0.9331    0.8925    0.9114      1502
weighted avg     0.9637    0.9647    0.9638      1502
```

---

## Project structure

```
.
├── app.py
├── tl_feature_extraction_best.keras
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install streamlit tensorflow pillow numpy
```

Or with a requirements file:

```bash
pip install -r requirements.txt
```

### 2. Place the model file

Make sure `tl_feature_extraction_best.keras` is in the same directory as `app.py`.

### 3. Run the app

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Requirements

```
streamlit>=1.35.0
tensorflow>=2.16.0
pillow>=10.0.0
numpy>=1.26.0
```

---

## Usage

1. Open the app in your browser.
2. Upload a JPG, PNG, or WEBP image of an orange.
3. The model returns:
   - A label: **Fresh Orange** or **Rotten Orange** 
   - A freshness score between 0 and 1
   - Individual class probabilities as progress bars

---

## Dataset

[Fruit Freshness Dataset v1](https://www.kaggle.com/datasets/user2036/fruit-freshness-dataset-v1) on Kaggle.

Classes: `orange`, `rottenoranges`

The test set was split 50/50 into test and validation sets before evaluation.

---

## Notes

- Preprocessing (MobileNetV2 pixel scaling to [-1, 1]) is built into the model graph, so raw pixel values are passed directly.
- The model was trained with data augmentation (random flip, rotation, zoom) applied only during training.
- Early stopping with patience 8 and ReduceLROnPlateau were used during training.
