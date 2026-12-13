
from enum import Enum

class EntryType(Enum):
    IMG = '_leftImg8bit'
    MASK = '_gtFine_color'

class DatasetType(Enum):
    TRAIN = 'train'
    VAL = 'val'
    TEST = 'test'

class PreloadSetting(Enum):
    NONE=0
    ALL=1

class DatasetSetting:
    def __init__(self, *,
            preloadSetting: PreloadSetting):
        self.preload = preloadSetting

class DatasetSettings:
    @staticmethod
    def fullyPreloaded():
        return DatasetSetting(preloadSetting=PreloadSetting.ALL)
    
    @staticmethod
    def lazyLoadingForAll() -> DatasetSetting:
        return DatasetSetting(preloadSetting=PreloadSetting.NONE)