import struct
from torch import nn
from torch.utils.data import Dataset
import numpy as np


class MNISTDataset(Dataset):
    def __init__(self, images_path, labels_path, transform=None):
        self.image_path = images_path
        self.label_path = labels_path
        self.transform = transform

        # Load raw images
        with open(self.image_path, 'rb') as img_file:
            magic, num, rows, cols = struct.unpack('>IIII', img_file.read(16))
            self.images = np.frombuffer(img_file.read(), dtype=np.uint8).reshape(-1, rows, cols)

        # Load raw labels
        with open(self.label_path, 'rb') as lbl_file:
            magic, num = struct.unpack('>II', lbl_file.read(8))
            self.labels = np.frombuffer(lbl_file.read(), dtype=np.uint8)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        # Apply transformations, if any
        if self.transform:
            image = self.transform(image)

        return image, label
    

# Define the neural network
class SimpleNN(nn.Module):
    def __init__(self, input_size: int, hidden_sizes: list, output_size: int):
        super(SimpleNN, self).__init__()
        
        # Define layers
        self.layers = nn.ModuleList()

        self.layers.append(nn.Linear(input_size, hidden_sizes[0]))  # Input to hidden layer
        for i in range(1, len(hidden_sizes)):
            self.layers.append(nn.Linear(hidden_sizes[i-1], hidden_sizes[i]))
        self.layers.append(nn.Linear(hidden_sizes[-1], output_size))

    def forward(self, x):
        # Define forward pass
        for layer in self.layers[:-1]:
            x = nn.functional.relu(layer(x))  # Apply ReLU activation to each layer output

        return self.layers[-1](x)