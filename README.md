# plant-disease-classifier

Plant disease classification from leaf photos (PlantVillage, 38 classes) with transfer learning on EfficientNetB0. Head first, then fine-tuning the last layers. Grad-CAM to see what the model looks at.

Note: PlantVillage photos are taken on a plain background, so the accuracy here won't carry over to real field photos.

## Run

Open `plant_disease_classifier.ipynb` in Colab with a GPU.

## Results

| | test accuracy | macro F1 |
|---|---|---|
| frozen backbone | | |
| fine-tuned | | |

The model is served in [plant-disease-api](https://github.com/LuchezarRadenkov/plant-disease-api).
