import torch
import torch.nn as nn
import torch.optim as optim
from dataset_manager import train_loader
from modelo_Black_white import ClasificadorImagenes

modelo = ClasificadorImagenes()
criterio = nn.CrossEntropyLoss()
optimizador = optim.Adam(modelo.parameters(), lr= 0.0005)

#!Proceso de entrenamiento, puede tomar unos minutos
print("entrenando...")
for epoch in range(20):
    for i, (imagenes, etiquetas) in enumerate(train_loader):

        prediccion =modelo(imagenes)
        loss = criterio(prediccion, etiquetas)
        
        optimizador.zero_grad()
        loss.backward()
        optimizador.step()
        
        if (i + 1) % 200 == 0:
            print(f"epoch [{epoch+1}/20], paso [{i+1}], loss: {loss.item():.4f}")

torch.save(modelo.state_dict(), "modelo_mnist.pth")
print("Entrenamiento finalizado y datos guardados")