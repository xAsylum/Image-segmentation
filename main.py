import sys
import csdataset.dataset as csd
import matplotlib.pyplot as plt
import torch
import numpy as np

from csdataset.model.prediction import Prediction

def visualize_sample(img: torch.Tensor, mask: torch.Tensor) -> None:
    img_hwc = img.detach().cpu().permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(img_hwc)
    axes[1].imshow(mask)
    plt.tight_layout()
    plt.show()

dataset = csd.create_dataset(
    path='/Users/jakubwieliczko/agh/python/Image-segmentation/data/test',
    datasetType=csd.DatasetType.TRAIN,
    datasetSetting=csd.DatasetSettings.lazyLoadingForBatches(16)
)

result = dataset[0]

total_ram_bytes = sum(
    img.nbytes 
    for img in dataset.imgs 
) + sum(
    img.nbytes 
    for img in dataset.masks
)

print(f"Size in RAM: {total_ram_bytes / (1024**2):.2f} MB ({total_ram_bytes} bytes)")

print(f"Dataset entries: {len(dataset)}")

result = dataset[18]
if result is not None:
    img, mask = result

pred = Prediction(img, mask)
#pred.show_with_mask()
pred.plot_interactive()