# Vegetable image classification with small CNNs

A set of convolutional neural networks, built from scratch in Keras, that classify photos of 15 kinds of vegetable. The best model reaches **94.6% test accuracy** using only 31x31 grayscale images and about 620,000 parameters.

![Confusion matrix of the final model on the test set](figures/confusion_matrix.png)

## Overview

The project compares nine models on the same data to see what actually improves a small image classifier:

- a one-layer baseline, to show what overfitting looks like
- deeper models with batch normalisation, dropout and L2 regularisation
- scaled-down versions of three well-known designs (VGG, ResNet and MobileNet)
- the same ideas at two image sizes, 31x31 and 128x128

All models are trained with class weights (the classes are uneven, from 249 to 956 training images), early stopping, and a checkpoint of the best epoch. They are compared on the validation set, and only the chosen model is scored on the test set.

This started as polytechnic coursework, which set the grayscale 31x31 and 128x128 input sizes. I later went back to it to fix bugs in the original pipeline and to add a proper evaluation.

## Results

| Model | Input | Parameters | Epochs | Validation accuracy |
|---|---|---|---|---|
| **Final model** | 31x31 | 621,967 | 35 | **94.4%** |
| Improved 128x128 | 128x128 | 13,074,319 | 50 | 91.7% |
| Base 128x128 | 128x128 | 5,244,047 | 28 | 90.8% |
| VGG-style | 31x31 | 356,879 | 30 | 89.6% |
| Improved 31x31 | 31x31 | 423,567 | 46 | 85.6% |
| ResNet-style | 31x31 | 34,975 | 23 | 81.7% |
| MobileNet-style | 31x31 | 107,087 | 25 | 80.2% |
| Base 31x31 | 31x31 | 805,199 | 24 | 70.4% |
| Improved 31x31 with augmentation | 31x31 | 423,567 | 44 | 69.5% |

The final model scores **94.6% on the test set** (2,837 of 3,000 images). These numbers come from a single run with a fixed random seed, so they can shift slightly between runs.

### What I found

- **A small model on small images was enough.** The final 31x31 model beats both 128x128 models, which have about 8 and 21 times as many parameters.
- **The baseline overfits badly.** It reaches 91.9% on the training images but 70.4% on validation. Batch normalisation, dropout and L2 regularisation close most of that gap.

  ![Training curves of the base 31x31 model](figures/training_curves_base_31.png)

  ![Training curves of the final 31x31 model](figures/training_curves_final_31.png)

- **Augmentation made things worse here.** Random flips, rotations and brightness changes dropped the improved 31x31 model from 85.6% to 69.5%. The model underfit: its training accuracy stayed below its validation accuracy. My first test of augmentation was invalid because a bug turned the augmented images almost black; this result is from the corrected pipeline.
- **Broccoli is the weak spot.** It is the class the model predicts too often (precision 0.841), mostly in place of Bean, Tomato, Pumpkin and Bitter Gourd. Tomato has the lowest recall (0.890).

### Where the model looks

Grad-CAM highlights the parts of an image that pushed the model towards its prediction. In many of these examples the red areas sit on the vegetable itself, though not in all of them.

![Grad-CAM heatmaps for one test image per class](figures/gradcam.png)

### What it gets wrong

The test images the final model misclassified with the most confidence, shown as the model sees them (31x31, grayscale).

![The most confident mistakes on the test set](figures/misclassified.png)

## Limitations

- **Grayscale input.** Colour is one of the clearest differences between vegetables, and every model here ignores it.
- **One dataset.** The images are close-up photos with similar framing. I have not tested the models on photos taken elsewhere.
- **One run per model.** I have not measured how much the results vary between runs.
- **Augmentation was tested on one model with one group of settings.** Milder settings or longer training might do better.

## Data

The notebook was built on a coursework copy of a 15-class vegetable image dataset: 9,028 training, 3,000 validation and 3,000 test images. The same classes and folder layout are publicly available as the [Vegetable Image Dataset](https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset) on Kaggle. The public version may have a different number of images per class, so results can differ slightly.

The images are not stored in this repository. Unzip the dataset so the folders look like this:

```
data/raw/
  train/
    Bean/
    Bitter_Gourd/
    ...          (15 class folders)
  validation/
  test/
```

## Setup

The project needs Python 3.9 to 3.11 (TensorFlow 2.15.0 does not support newer versions).

```bash
git clone https://github.com/isoh375/agricultural-vision.git
cd agricultural-vision
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

This runs on the CPU. To train on an NVIDIA GPU, use Linux or WSL2 and add the CUDA libraries:

```bash
pip install --extra-index-url https://pypi.nvidia.com "tensorflow[and-cuda]==2.15.0"
```

## Usage

Start Jupyter and run the notebook from top to bottom:

```bash
jupyter notebook notebooks/main_analysis.ipynb
```

Training all nine models took about 30 minutes on an RTX 4070 SUPER. Trained models are saved to `models/`.

To print a text description of a saved model's architecture:

```bash
python src/model_summary.py models/final_31_best.h5
```

## Project structure

```
data/raw/          dataset images (not uploaded, see Data)
notebooks/         main_analysis.ipynb: the full analysis, with outputs
                   experiments.ipynb: seed, colour and augmentation experiments (not run yet)
src/               model_summary.py: describe a saved model
                   predict.py: placeholder, not implemented yet
models/            trained models (not uploaded)
figures/           figures used in this README
requirements.txt   pinned dependencies
```
