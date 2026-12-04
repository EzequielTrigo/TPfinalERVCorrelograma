import os
import cv2
import pandas as pd
from skimage import color
import numpy as np

def histograma(imagen,cantColoresPorCanal):
    "recibe una imagen con colores cuantizados y devuelve el histograma normalizado"
    histograma=np.bincount(imagen.ravel(), minlength=cantColoresPorCanal**3)
    return histograma/histograma.sum()