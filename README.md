# Plant Disease Classification with Transfer Learning

[![CI](https://github.com/LuchezarRadenkov/plant-disease-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/LuchezarRadenkov/plant-disease-classifier/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LuchezarRadenkov/plant-disease-classifier/blob/main/plant_disease_classifier.ipynb)

Classifies 38 plant/disease classes from a photo of a leaf (PlantVillage, ~54k images) using a pretrained EfficientNetB0, two-stage fine-tuning and Grad-CAM to check *where* the model looks.

**Stack:** Python · TensorFlow/Keras · tf.data · TensorFlow Datasets · scikit-learn · matplotlib

## Highlights

- **Data pipeline:** `tf.data` with caching, prefetching and on-GPU augmentation; 80/10/10 split
- **Transfer learning in two stages:**
  1. frozen EfficientNetB0 backbone + new head (GAP → Dropout → Dense), LR 1e-3
  2. fine-tune the last 40 layers with BatchNorm kept frozen, LR 1e-5
- **Class imbalance:** class weights; per-class precision/recall and confusion matrix
- **Explainability:** Grad-CAM heatmaps on correct and wrong predictions
- **Honest limits:** a section on why 99% on PlantVillage (lab photos, uniform background) does not mean 99% in a real field
- Exports `.keras` model + `class_names.json`, which are served by [plant-disease-api](https://github.com/LuchezarRadenkov/plant-disease-api)

## Results

> Fill in after the Colab GPU run.

| Model | Test accuracy | Macro-F1 | Params |
|---|---|---|---|
| EfficientNetB0, head only | | | |
| EfficientNetB0, fine-tuned | | | |

## Run it

**Colab (GPU):** click the badge, *Runtime → Change runtime type → T4 GPU*, *Run all*.

Data comes from TFDS `plant_village`; if that download fails, the notebook falls back to Kaggle via `kagglehub`. `DATA_SOURCE = "synthetic"` runs the whole pipeline offline for a quick code check.

## Notes

The notebook's explanations are written in Bulgarian (study notes); code is in English.

## Next steps

Evaluate on PlantDoc (real field photos), TFLite export for mobile, Gradio demo, mixed precision.
