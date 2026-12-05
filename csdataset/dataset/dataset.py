import cv2
from cv2.typing import MatLike
from csdataset.dataset.types import DatasetSetting, EntryType, PreloadSetting
from torch.utils.data import Dataset
from torch import Tensor
from csdataset.model.feature import convert_mask
import torch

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
            case PreloadSetting.BATCH:
                return self.get_from_batch_preload(idx)
    
    def __len__(self):
        return len(self.paths)

    def get_from_batch_preload(self, idx):
        batch_size = self.setting.batch_settings
        assert batch_size is not None and batch_size > 0

        target_batch = idx // batch_size
        if target_batch != self.current_batch_idx:
            start = target_batch * batch_size
            end = min(start + batch_size, len(self.paths))

            self.imgs = []
            self.masks = []
            for img_path, mask_path in self.paths[start:end]:
                img, mask = self.load_from_paths(img_path, mask_path)
                self.imgs.append(img)
                self.masks.append(mask)

            self.current_batch_idx = target_batch

        offset = idx % batch_size
        return self.imgs[offset], self.masks[offset]

    def load_from_paths(self, img_path, mask_path) -> tuple[Tensor, Tensor]:
        img_bgr = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        img = torch.as_tensor(img_bgr, dtype=torch.float32).permute(2, 0, 1) / 255.0
        mask = convert_mask(torch.from_numpy(cv2.cvtColor(cv2.imread(mask_path), cv2.COLOR_BGR2RGB)))
        return img, mask
