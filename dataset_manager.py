import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

#!Util para llamar al apartado de imagenes de numeros en blanco y negro MNIST

transformacion = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_set = datasets.MNIST(root="./datos", train=True, download=True, transform=transformacion)
test_set = datasets.MNIST(root="./datos", train=False, download=True, transform=transformacion)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader = DataLoader(test_set, batch_size=64, shuffle=False)

print(f"Imagenes de entrenamiento: {len(train_set)}")