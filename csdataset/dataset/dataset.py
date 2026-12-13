import cv2
from csdataset.dataset.types import DatasetSetting, EntryType, PreloadSetting
from torch.utils.data import Dataset
from torch import Tensor
from csdataset.model.feature import convert_mask
import torch

cv2.setNumThreads(0)

class CityScapesDataset(Dataset):
    def __init__(self,
            dataset_setting: DatasetSetting,
            dataset_paths: dict[str, dict[EntryType, str]]):
        self.setting = dataset_setting
        self.paths = []
        self.imgs = []
        self.masks = []
        self.current_batch_idx: int | None = None
        for key in dataset_paths:
            paths = dataset_paths.get(key)
            if not paths:
                continue
            img_path = paths.get(EntryType.IMG)
            mask_path = paths.get(EntryType.MASK)

            if not img_path or not mask_path:
                continue

            self.paths.append((img_path, mask_path))
            if self.setting.preload == PreloadSetting.ALL:
                img, mask = self.load_from_paths(img_path, mask_path)
                self.imgs.append(img)
                self.masks.append(mask)

        assert(len(self.imgs) == len(self.masks))

    def __getitem__(self, idx:int) -> tuple[Tensor, Tensor] | None:
        if idx >= len(self):
            raise IndexError
        match self.setting.preload:
            case PreloadSetting.ALL:
                return self.imgs[idx], self.masks[idx]
            case PreloadSetting.NONE:
                img_path, mask_path = self.paths[idx]
                return self.load_from_paths(img_path, mask_path) 

    def __len__(self):
        return len(self.paths)
    
    def load_from_paths(self, img_path: str, mask_path: str) -> tuple[Tensor, Tensor]:
            img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img = torch.from_numpy(img_rgb).permute(2, 0, 1).contiguous()

            mask_rgb = cv2.cvtColor(cv2.imread(mask_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            mask = convert_mask(mask_rgb)
            return img, mask