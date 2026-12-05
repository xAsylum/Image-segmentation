from csdataset.dataset.importer import DatasetImport
from csdataset.dataset.types import DatasetType, DatasetSettings, DatasetSetting
from csdataset.dataset.dataset import CityScapesDataset

def create_dataset(
        path: str,
        datasetType: DatasetType,
        datasetSetting: DatasetSetting) -> CityScapesDataset:
    importer = DatasetImport()

    datasetPaths = importer.construct_dataset(
        path,
        datasetType
    )

    dataset = CityScapesDataset(
        datasetSetting,
        datasetPaths
    )
    return dataset