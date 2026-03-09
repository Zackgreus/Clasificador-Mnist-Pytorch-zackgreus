# Clasificador-Mnist-Pytorch-zackgreus
Implementación de una Red Neuronal Convolucional (CNN) con PyTorch para la clasificación de dígitos escritos a mano utilizando el dataset MNIST.

## Características
- **Arquitectura**: Modelo CNN simple con capas convolucionales, de pooling y lineales.
- **Entrenamiento**: Script dedicado para entrenar el modelo desde cero.
- **Inferencia**: Funcionalidad para cargar una imagen propia (`draw.png`) y clasificar el número.

## Tecnologías
- Python
- PyTorch
- Torchvision
- PIL (Pillow)

## Cómo ejecutarlo
1. Instala las dependencias: `pip install torch torchvision pillow`
2. Entrena el modelo: `python entrenar_imagenes.py`
3. Abrir el archivo del clasificador: `python clasificar_dibujo.py`
4. Modificar el archivo: `draw.png` !solo detecta numeros en blanco y negro! toma de referencia el que esta de base (es valido usar dibujos a mano o digitales)
