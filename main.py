import sys
import csdataset.dataset as csd
import matplotlib.pyplot as plt
from cv2.typing import MatLike

dataset = csd.create_dataset(
    path='/Users/jakubwieliczko/agh/python/Image-segmentation/data/test',
    datasetType=csd.DatasetType.TRAIN,
    datasetSetting=csd.DatasetSettings.lazyLoadingForBatches(16)
)

print(f"Dataset entries: {len(dataset)}")

result = dataset[0]

total_ram_bytes = sum(
    img.nbytes 
    for img in dataset.imgs 
) + sum(
    img.nbytes 
    for img in dataset.masks
)

print(f"Size in RAM: {total_ram_bytes / (1024**2):.2f} MB ({total_ram_bytes} bytes)")

result = dataset[17]
assert(type(result) == tuple)
img, mask = result
plt.imshow(img)
plt.show()

result = dataset[18]
assert(type(result) == tuple)
img, mask = result
plt.imshow(mask)
plt.show()
result = dataset[37]

assert(type(result) == tuple)
img, mask = result
plt.imshow(img)
plt.show()