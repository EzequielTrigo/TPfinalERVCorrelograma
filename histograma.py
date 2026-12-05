import os
import cv2
import pandas as pd
from skimage import color
import numpy as np

carpetaAumentadas = "./imagenesAumentadas/"

imagenes = os.listdir(carpetaAumentadas)

cantColoresPorCanal = 4
distancias = [1, 10, 20, 40]
valCol = np.linspace(0,255,cantColoresPorCanal+1)[1:].astype(np.uint8)
colores = [[r,g,b] for r in range(cantColoresPorCanal) for g in range(cantColoresPorCanal) for b in range(cantColoresPorCanal) ]
#64*4*64=16384

def histograma(imagen,cantColoresPorCanal):
    "recibe una imagen con colores cuantizados y devuelve el histograma normalizado"
    histograma=np.bincount(imagen.ravel(), minlength=cantColoresPorCanal**3)
    return histograma/histograma.sum()

def crearFeatureBaseHistograma():
    n = cantColoresPorCanal
    n_col = n**3
    featureBase = np.zeros((len(imagenes), n_col), dtype=np.uint32)
    porcentaje = 0
    for numeroDeImagen, imagen in enumerate(imagenes, 1):
        im = cv2.imread(carpetaAumentadas + imagen)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = np.digitize(im, valCol, right=True)
        idx = im[:,:,0] + im[:,:,1]*n + im[:,:,2]*n**2     # (alto, ancho), un índice de color por píxel
        histogramaImagen = histograma(idx, cantColoresPorCanal)
        featureBase[numeroDeImagen-1] = histogramaImagen
    return featureBase

def crearYguardarFeatureBaseHistograma():
    featureBase = crearFeatureBaseHistograma()
    np.save("featureBaseHistograma.npy", featureBase)

def cargarFeatureBaseHistograma():
    try:
        featureBase = np.load("featureBaseHistograma.npy")
        return featureBase
    except FileNotFoundError:
        print("Archivo no encontrado")
        return None

crearYguardarFeatureBaseHistograma()