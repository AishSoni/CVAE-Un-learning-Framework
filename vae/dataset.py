import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import numpy as np

# Fashion-MNIST class names
FASHION_CLASSES = [
    'T-shirt',    # 0
    'Trouser',    # 1
    'Pullover',   # 2
    'Dress',      # 3
    'Coat',       # 4
    'Sandal',     # 5
    'Shirt',      # 6
    'Sneaker',    # 7
    'Bag',        # 8
    'Ankle-boot', # 9
]

class FashionMNIST_Custom(Dataset):
    def __init__(self, digits, data_path, train=True, transform=None, download=True):
        self.digits = digits
        self.data_path = data_path
        self.train = train
        self.transform = transform

        # Load Fashion-MNIST dataset
        if self.train:
            self.dataset = datasets.FashionMNIST(root=self.data_path, train=True, transform=None, download=download)
        else:
            self.dataset = datasets.FashionMNIST(root=self.data_path, train=False, transform=None, download=False)

        # Filter dataset to include only specified classes
        self.indices = [i for i, (image, label) in enumerate(self.dataset) if label in digits]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        idx = self.indices[idx]
        image, label = self.dataset[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

class FashionMNIST_Custom_Noisy(Dataset):
    def __init__(self, digits, data_path, train=True, transform=None, download=True):
        self.digits = digits
        self.data_path = data_path
        self.train = train
        self.transform = transform

        # Load Fashion-MNIST dataset
        if self.train:
            self.dataset = datasets.FashionMNIST(root=self.data_path, train=True, transform=None, download=download)
        else:
            self.dataset = datasets.FashionMNIST(root=self.data_path, train=False, transform=None, download=False)

        # Filter dataset to include only specified classes
        self.indices = [i for i, (image, label) in enumerate(self.dataset) if label in digits]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        if torch.rand(1) < 0.09:
            return torch.randn(1, 28, 28), 10
        idx = self.indices[idx]
        image, label = self.dataset[idx]

        if self.transform:
            image = self.transform(image)

        return image, label
        
# # Define the classes you want to include
# selected_classes = [0, 1, 2]  # T-shirt, Trouser, Pullover

# # Define your data path
# data_path = './data'

# # Create a custom dataset
# custom_train_dataset = FashionMNIST_Custom(digits=selected_classes, data_path=data_path, train=True, transform=transforms.ToTensor())
# custom_test_dataset = FashionMNIST_Custom(digits=selected_classes, data_path=data_path, train=False, transform=transforms.ToTensor())

# # Create data loaders
# batch_size = 64
# train_loader = DataLoader(dataset=custom_train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
# test_loader = DataLoader(dataset=custom_test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
