# U-Net in PyTorch

By Abhinav Kumar

This project builds a U-Net in PyTorch and trains it to separate a material, such as wood, leather or glass, from the background of a photo.

**On 200 test photos, the predicted masks reach a mean IoU of 0.87.**

![From photo to mask for two test photos](results/steps.png)

Two test photos on their way through the network: a good result, and a weaker one where too much is marked. The background is blue in the overlay.

## The network

![U-Net architecture](results/architecture.png)

- **The encoder (blue)** shrinks the photo step by step. It learns what is in the photo, but loses the exact position.
- **The decoder (orange)** enlarges the result again, back to the size of the photo.
- **The skip connections (dashed)** pass the fine details of the encoder directly to the decoder. This is why U-Net can draw sharp outlines.

The last layer gives one value per pixel. The sigmoid function turns it into the probability that the pixel belongs to the material. Pixels above 0.5 form the mask.

The first U-Net (Ronneberger et al., 2015) used no batch normalization and gave a mask smaller than the photo. Here the convolutions are padded, so photo and mask have the same size.

## How we used it

![Steps of the project](results/pipeline.png)

The network learns with the binary cross-entropy over all $N$ pixels, with the true mask $y_i$ and the predicted probability $p_i$:

```math
L = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log p_i + (1 - y_i) \log (1 - p_i) \right]
```

Two scores compare the predicted mask $A$ with the true mask $B$. Both are 1 for a perfect mask:

```math
\text{IoU} = \frac{|A \cap B|}{|A \cup B|}, \qquad \text{Dice} = \frac{2\,|A \cap B|}{|A| + |B|}
```

## Training

| Setting | Value |
|---|---|
| Photos | 700 training, 100 validation, 200 test |
| Photo size | 256 x 256 |
| Epochs, batch size | 50, 16 |
| Optimizer | Adam, learning rate 0.001, falling to zero along a cosine |
| Augmentation | Random horizontal flips |
| Time | 11 minutes on an RTX 4080 laptop GPU |
| Best epoch | 41, with a validation IoU of 0.883 |

![Loss and validation scores per epoch](results/training.png)

## Test results

In most photos the material fills a large part of the picture. Marking the whole photo as material already gives a high score, so the table shows it for comparison.

| Material | Photos | IoU | Dice | Pixel accuracy | IoU if everything is marked |
|---|---|---|---|---|---|
| Wood | 20 | 0.940 | 0.960 | 0.950 | 0.876 |
| Stone | 23 | 0.930 | 0.961 | 0.940 | 0.894 |
| Leather | 26 | 0.908 | 0.949 | 0.925 | 0.785 |
| Fabric | 18 | 0.884 | 0.933 | 0.891 | 0.871 |
| Plastic | 22 | 0.867 | 0.922 | 0.885 | 0.807 |
| Foliage | 15 | 0.862 | 0.920 | 0.883 | 0.800 |
| Water | 16 | 0.862 | 0.910 | 0.897 | 0.795 |
| Glass | 17 | 0.820 | 0.890 | 0.846 | 0.727 |
| Metal | 23 | 0.809 | 0.888 | 0.838 | 0.754 |
| Paper | 20 | 0.802 | 0.875 | 0.832 | 0.761 |
| **All** | **200** | **0.870** | **0.922** | **0.890** | **0.808** |

![IoU per material](results/test_iou.png)

U-Net has a higher mean IoU for every material. The gain is largest for leather (0.12) and smallest for fabric (0.01).

![Six test photos with the true and the predicted mask](results/predictions.png)

Six random test photos. Clear shapes such as the bracelet work well. The gaps between the knitted dolls are missed.

## Run it

1. Download the [Flickr Material Database](https://people.csail.mit.edu/celiu/CVPR2010/FMD/) and unpack it into `FMD_data`, so that it contains the folders `image` and `mask`.
2. Install the packages and start the training:

```bash
pip install -r requirements.txt
python train.py
```

For an NVIDIA GPU, install PyTorch with the command from [pytorch.org](https://pytorch.org/get-started/locally/) first. The script saves the weights as `unet_fmd.pth`, and the tables and plots in `results/`.

| Option | Meaning |
|---|---|
| `--test-only` | Test saved weights without training |
| `--material` | Use one material only, for example `leather` |
| `--epochs`, `--batch-size`, `--lr`, `--size` | Training settings |
| `--data`, `--weights`, `--output-dir` | Where the files are |

The weights are not in this repository, because the file (124 MB) is over GitHub's limit.

## Limitations

- **It does not name the material.** It only separates material from background.
- **It is not better on every photo.** It beats marking the whole photo on 108 of the 200 test photos. When the material fills the picture, there is little to gain.
- **Small gaps get lost,** as with the knitted dolls.

## Files

- `unet.py`: the network
- `dataset.py`: loads the photos and masks
- `train.py`: training, test, tables and plots
- `diagrams.py`: draws the two diagrams
- `results/`: plots, diagrams, and tables as CSV files

## References

- O. Ronneberger, P. Fischer and T. Brox, [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), MICCAI 2015
- L. Sharan, R. Rosenholtz and E. H. Adelson, "Material perception: What can you see in a brief glance?", Journal of Vision, 14(9), 2014. This is the source of the photos, which were collected from Flickr under Creative Commons licenses.
