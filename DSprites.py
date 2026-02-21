# dsprites_dataset.py
import os
import urllib.request
import numpy as np
import torch
from torch.utils.data import Dataset

class DSpritesDataset(Dataset):
    """
    dSprites dataset (https://github.com/deepmind/dsprites-dataset)
    Automatically downloads the .npz file if missing.
    """
    URL = "https://github.com/deepmind/dsprites-dataset/raw/master/dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"
    FILENAME = "dsprites.npz"

    def __init__(self, root="data/dsprites", download=True, transform=None):
        self.root = root
        self.path = os.path.join(root, self.FILENAME)
        self.transform = transform

        os.makedirs(root, exist_ok=True)

        if download and not os.path.exists(self.path):
            print("Downloading dSprites ...")
            urllib.request.urlretrieve(self.URL, self.path)
            print("Done.")

        data = np.load(self.path, allow_pickle=True, encoding="latin1")
        self.imgs = data["imgs"]  # shape: (737280, 64, 64), binary images

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img = torch.tensor(self.imgs[idx], dtype=torch.float32).unsqueeze(0)
        # Convert from (1, 64, 64) to a tensor like MNIST
        if self.transform:
            img = self.transform(img)
        return img, 0  # no labels in dSprites
