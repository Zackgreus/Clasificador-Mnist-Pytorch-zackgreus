import torch
import torch.nn as nn

#Clase de LA IA
class ClasificadorImagenes(nn.Module):
    def __init__(self):
        super(ClasificadorImagenes, self).__init__()
        
        #?in_channels=1 --> una dimension blanco y negro.
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) 
        self.relu = nn.ReLU()                            
        self.fc1 = nn.Linear(16 * 14 * 14, 10)
        
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        return x
    
modelo = ClasificadorImagenes()
#[Batch=1, Canal=1, Alto=28, Ancho=28]
input_prueba = torch.randn(1, 1, 28, 28) 
output = modelo(input_prueba)

print("Clasificador Completado")