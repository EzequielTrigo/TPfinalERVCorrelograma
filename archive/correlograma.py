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
def crearFeatureBase():
    featureBase=[]
    i=0
    for imagen in imagenes:
        im = cv2.imread(carpetaAumentadas+imagen)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = np.digitize(im, valCol,right=True)
        im = valCol[im]
        im= cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        
        for x in range(im.shape[1]):
            for y in range(im.shape[0]):
                for distancia in distancias:
                    array=(probDePixelDeColorADistancia(im, x, y, distancia))
                    featureBase.append(array)

        i+=1
        valorPorcentaje=(i/len(imagenes)*100)//1 
        if (valorPorcentaje > porcentaje):
            print(str(valorPorcentaje)+"%"+", cantImagenesAgregadas: "+str(i*3))
            porcentaje=valorPorcentaje
    return featureBase

def probDePixelDeColorADistancia(im, x, y, distancia):
    array = []
    for color in colores: 
        dx, dy = np.mgrid[-distancia:distancia+1, -distancia:distancia+1]

        mascara = dx**2 + dy**2 == distancia**2

        nx = x + dx[mascara]
        ny = y + dy[mascara]

        validos = (nx >= 0) & (nx < im.shape[1]) & (ny >= 0) & (ny < im.shape[0])

        nx, ny = nx[validos], ny[validos]
        totalPixeles = np.count_nonzero(validos)
        pixelesDelColor = np.sum(np.all(im[ny, nx] == color, axis=1))
        array.append(pixelesDelColor/totalPixeles)

    return array

featureBase = crearFeatureBase()