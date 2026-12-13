from enum import Enum
from typing import Tuple

import numpy as np
import torch

class Feature(Enum):  #   Id          (  R,   G,   B)
    UNLABELED =            0,         (  0,   0,   0)
    TRUCK =                1,         (  0,   0,  70)
    CARAVAN =              2,         (  0,   0,  90)
    TRAILER =              3,         (  0,   0, 110)
    CAR =                  4,         (  0,   0, 142)
    MOTORCYCLE =           5,         (  0,   0, 230)
    BUS =                  6,         (  0,  60, 100)
    TRAIN =                7,         (  0,  80, 100)
    BUILDING =             8,         ( 70,  70,  70)
    SKY =                  9,         ( 70, 130, 180)
    GROUND =              10,         ( 81,   0,  81)
    WALL =                11,         (102, 102, 156)
    VEGETATION =          12,         (107, 142,  35)
    DYNAMIC =             13,         (111,  74,   0)
    BICYCLE =             14,         (119,  11,  32)
    ROAD =                15,         (128,  64, 128)
    BRIDGE =              16,         (150, 100, 100)
    TERRAIN =             17,         (152, 251, 152)
    POLE =                18,         (153, 153, 153)
    GUARD_RAIL =          19,         (180, 165, 180)
    FENCE =               20,         (190, 153, 153)
    PERSON =              21,         (220,  20,  60)
    TRAFFIC_SIGN =        22,         (220, 220,   0)
    RAIL_TRACK =          23,         (230, 150, 140)
    SIDEWALK =            24,         (244,  35, 232)
    TRAFFIC_LIGHT =       25,         (250, 170,  30)
    PARKING =             26,         (250, 170, 160)
    RIDER =               27,         (255,   0,   0)

    def get_id(self) -> int:
        return self.value[0]

    def get_color(self) -> Tuple[int, int, int]:
        return self.value[1]

class FeatureCategory(Enum):
    VOID =         {0, 10, 13}
    FLAT =         {15, 23, 24, 26}
    CONSTRUCTION = {8, 11, 16, 19, 20}
    OBJECT =       {18, 22, 25}
    NATURE =       {12, 17}
    SKY =          {9}
    HUMAN =        {21, 27}
    VEHICLE =      {1, 2, 3, 4, 5, 6, 7, 14}

    def included(self, id: int) -> bool:
        return id in self.value

_FEATURE_FROM_COLOR = {
    feature.get_color(): feature for feature in Feature
}

_FEATURE_FROM_ID = {
    feature.get_id(): feature for feature in Feature
}

def feature_from_id(id: int) -> Feature:
    return _FEATURE_FROM_ID[id]

_COLOR_LUT = np.full(1 << 24, 255, dtype=np.uint8)
for feature in _FEATURE_FROM_COLOR.values():
    r, g, b = feature.get_color()
    _COLOR_LUT[(r << 16) | (g << 8) | b] = feature.get_id()

def convert_mask(mask_rgb: np.ndarray) -> torch.Tensor:
    mask_np = np.asarray(mask_rgb, dtype=np.int32)
    packed = (mask_np[..., 0] << 16) | (mask_np[..., 1] << 8) | mask_np[..., 2]
    return torch.from_numpy(_COLOR_LUT[packed])