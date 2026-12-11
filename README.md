# Urban Change Detection on Sentinel-2 Images (OSCD)

A small image processing and deep learning project that detects urban change (new buildings, new roads, construction) between two satellite images of the same place taken on different dates. It is written in Python (PyTorch) and trained in Google Colab.

## 1. What this project does

Given a "before" and an "after" satellite image, the program outputs a mask that marks every pixel where urban change happened.

The project compares two approaches:

- Classical baseline: change vector analysis plus Otsu thresholding (no learning)
- Learned model: a small U-Net, followed by morphological clean-up (opening and removal of tiny blobs)

## 2. Dataset

OSCD (Onera Satellite Change Detection):

- 24 pairs of multispectral Sentinel-2 images from 2015 to 2018, taken in cities around the world
- Each image has 13 spectral bands at 10 m to 60 m resolution (10 m per pixel for the bands used here)
- Pixel-level labels: 0 = no change, 1 = change (urban changes only)
- 14 pairs are used for training and 10 for testing

The dataset is not stored in this repository. It is downloaded automatically with TorchGeo (`OSCD(..., download=True)`). If the automatic download fails, the zip files can be downloaded from IEEE DataPort (free account) and placed in a folder called `data`.

License note: the change labels are released under Creative Commons BY-NC-SA, and the images are modified Copernicus Sentinel data. This project is for non-commercial, educational use.

## 3. Method

Bands used: B02 (blue), B03 (green), B04 (red), B08 (near-infrared).

Pipeline:

1. Split: the 14 training pairs are divided into 11 for training and 3 for validation. The 10 test pairs are used only once at the end.
2. Normalization: each band is standardized (subtract the mean, divide by the standard deviation). The statistics come from the training images only and are saved in `config.json`.
3. Patches: the model trains on random 96x96 pixel crops of the images.
4. Augmentation: random flips and 90-degree rotations, applied identically to the before image, the after image and the mask.
5. Early fusion: the before and after images are stacked into one 8-channel input (4 bands x 2 dates).
6. Model: a small U-Net (3 resolution levels, 16 base filters), which outputs one change score per pixel.
7. Loss: binary cross-entropy with a positive-class weight, because only a few percent of pixels are "change".
8. Training: Adam optimizer, learning rate 1e-3, batch size 16, 40 epochs. The checkpoint with the best validation F1 is kept.
9. Threshold: the decision threshold is chosen on the validation images, not on the test images.
10. Post-processing: morphological opening and removal of connected components smaller than a minimum area.
11. Baseline: change vector analysis (length of the band-difference vector per pixel) with Otsu's automatic threshold.

## 4. Metrics

Computed on all pixels of the test images:

- Precision: of the pixels predicted as change, how many were really change
- Recall: of the real change pixels, how many were found
- F1: balance of precision and recall
- IoU: overlap between the predicted and the true change mask

Accuracy is not reported as the main metric, because most pixels are "no change" and a model that predicts "no change" everywhere would already score above 95%.

## 5. Results

Test set (10 image pairs), threshold chosen on validation:

- Baseline (change vector analysis + Otsu): Precision XX, Recall XX, F1 XX, IoU XX
- U-Net: Precision XX, Recall XX, F1 XX, IoU XX
- U-Net + morphological clean-up: Precision XX, Recall XX, F1 XX, IoU XX

Example predictions (before, after, ground truth, prediction):

![Test example 0](results/test_0.png)
![Test example 1](results/test_1.png)
![Test example 2](results/test_2.png)

## 6. Repository structure

- `README.md`: this file
- `model.py`: the U-Net model definition
- `weights/best_model.pth`: trained model weights
- `config.json`: settings needed to use the model (bands, patch size, normalization mean and std, threshold, model size)
- `requirements.txt`: Python packages and versions
- `results/`: example result figures
- `notebooks/`: the Google Colab notebook with the full training code (if included)

## 7. How to run

Training (Google Colab):

1. Open the notebook in Google Colab and enable a GPU (Runtime > Change runtime type > T4 GPU).
2. Install the packages: `pip install torchgeo rasterio`
3. Run the cells in order: setup, dataset download, split and normalization, model, training, threshold selection, test evaluation, clean-up and baseline, figures.

Using the trained model on your own image pair:

```python
import json
import torch
import torch.nn.functional as F
from model import SmallUNet

cfg = json.load(open("config.json"))
model = SmallUNet(cfg["in_channels"], cfg["base"])
model.load_state_dict(torch.load("weights/best_model.pth", map_location="cpu"))
model.eval()

mean = torch.tensor(cfg["mean"]).view(1, -1, 1, 1)
std = torch.tensor(cfg["std"]).view(1, -1, 1, 1)

# img: float tensor of shape (2, 4, H, W) = before and after images,
# bands in the order B02, B03, B04, B08, with raw (not normalized) values
def predict(img):
    H, W = img.shape[-2:]
    x = ((img - mean) / std).reshape(1, -1, H, W)
    ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    with torch.no_grad():
        prob = torch.sigmoid(model(x))[0, 0, :H, :W]
    return prob > cfg["threshold"]   # boolean change mask
```

## 8. Limitations

- OSCD is small (14 labeled training pairs), so results vary a lot between cities.
- Images have 10 m per pixel, so small buildings are only a few pixels wide.
- Seasonal and lighting differences between dates can still cause false detections.
- The validation set has only 3 images, so the chosen threshold and best epoch are somewhat noisy.
- The model only detects urban change; other kinds of change (crops, water level, etc.) are not labeled in the dataset.

## 9. Possible improvements

- Use more spectral bands or spectral indices (for example NDVI)
- Siamese networks, which process each date separately before comparing
- Stronger augmentation, a Dice loss, or cross-validation over the training cities

## 10. Credits and citation

Dataset and original paper:

R. Caye Daudt, B. Le Saux, A. Boulch, Y. Gousseau. "Urban Change Detection for Multispectral Earth Observation Using Convolutional Neural Networks." IEEE International Geoscience and Remote Sensing Symposium (IGARSS), 2018.

Sentinel-2 data: modified Copernicus Sentinel data (2015 to 2018). Dataset loading: TorchGeo.

Authors: Carla Stefanov, Eduard Nebunu, Diandra Dimitriu
