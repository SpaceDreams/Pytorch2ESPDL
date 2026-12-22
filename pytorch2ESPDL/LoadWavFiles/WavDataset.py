from torch.utils.data import Dataset
from .WavClass import AudioStruct

class WavDataset(Dataset):
    """This class is modeled off of pytorch's example 
    `here <https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html#creating-a-custom-dataset-for-your-files>`_
    """
    def __init__(self, WavData:AudioStruct, transform=None, target_transform=None):
        """Initializes the dataset with the AudioStruct type 

        :param WavData: This is the AudioStruct data.
        :param transform: This is the transform which must be a class with forward defined.
        :param target_transform: This is an unused feature.
        """
        self.WavData = WavData # This needs to be an audiostruct
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.WavData)

    def __getitem__(self, idx):
        sample, label = self.WavData[idx]
        if self.transform:
            sample = self.transform(sample)
        if self.target_transform:
            label = self.target_transform(label)
        return sample, label
