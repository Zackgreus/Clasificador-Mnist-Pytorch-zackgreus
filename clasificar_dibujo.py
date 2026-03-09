import torch
from PIL import Image, ImageOps
import torchvision.transforms as transforms
from modelo_Black_white import ClasificadorImagenes

#Carga del modelo
modelo = ClasificadorImagenes()
modelo.load_state_dict(torch.load("modelo_mnist.pth"))
#!Estado de evaluacion para que no cambien o se actualizen los datos del entrenamiento
modelo.eval()

def procesar_imagen(ruta):
    #Escala de grises
    img = Image.open(ruta).convert('L')
    #Invertir colores del dibujo
    img = ImageOps.invert(img)
    #Redimensionar 28x28
    img = img.resize((28, 28))
    #Transformar a tensor
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    return transform(img).unsqueeze(0)

# 2. Clasificar tu dibujo
imagen_procesada = procesar_imagen("draw.png")
with torch.no_grad():
    salida = modelo(imagen_procesada)
    prediccion = torch.argmax(salida, dim=1)

print(f"La IA dice que dibujaste un: {prediccion.item()}")