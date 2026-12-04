import os
import cv2
import pandas as pd
from skimage import color
import numpy as np

carpetaAumentadas = "./imagenesAumentadas/"

imagenes = os.listdir(carpetaAumentadas)

cantColoresPorCanal = 4
distancias = [1, 10, 20]
valCol = np.linspace(0,255,cantColoresPorCanal+1)[1:].astype(np.uint8)
colores = [[r,g,b] for r in range(cantColoresPorCanal) for g in range(cantColoresPorCanal) for b in range(cantColoresPorCanal) ]
#64*4*64=16384
def crearFeatureBase():
    featureBase=np.zeros((len(imagenes), len(distancias),cantColoresPorCanal**3,cantColoresPorCanal**3), dtype=np.float32)
    i2=0
    porcentaje=0
    for imagen in imagenes:
        im = cv2.imread(carpetaAumentadas+imagen)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = np.digitize(im, valCol,right=True)
        #im = valCol[im] no nos interesa el valor real del color para calcular dla probabilidad 
        cantidadDeVotosPorColorYDistancia = np.zeros((len(distancias), cantColoresPorCanal**3, cantColoresPorCanal**3), dtype=np.uint32)
        cantidadDepixelesValidosSegunDistancia = np.zeros((len(distancias), cantColoresPorCanal**3, cantColoresPorCanal**3), dtype=np.uint32)
        for i, distancia in enumerate(distancias):
            dx, dy = np.mgrid[-distancia:distancia+1, -distancia:distancia+1]
            array = np.zeros(cantColoresPorCanal**3, dtype=np.uint32)
            mascara = np.maximum(np.abs(dx), np.abs(dy)) == distancia
            for x in range(im.shape[1]):
                for y in range(im.shape[0]):
                    cantidadDePixelesDeCadaColor, cantidadValidos=(probDePixelDeADistancia(im, x, y, dx, dy, mascara))
                    r,g,b = im[y,x]
                    cantidadDeVotosPorColorYDistancia[i,r+g*(cantColoresPorCanal)+b*(cantColoresPorCanal**2),:] += cantidadDePixelesDeCadaColor
                    cantidadDepixelesValidosSegunDistancia[i,r+g*(cantColoresPorCanal)+b*(cantColoresPorCanal**2),:] += cantidadValidos

        probaDePixelesDeColorSegunDistancia=np.divide(cantidadDeVotosPorColorYDistancia, 
                                                      cantidadDepixelesValidosSegunDistancia, 
                                                      out=np.zeros_like(cantidadDeVotosPorColorYDistancia, dtype=np.float32), 
                                                      where=cantidadDepixelesValidosSegunDistancia!=0)
        
        featureBase[i2] = probaDePixelesDeColorSegunDistancia
        i2+=1
        valorPorcentaje=(i2/len(imagenes)*100)//1 
        print("Procesando imagenes: "+str(i2))
        if (valorPorcentaje > porcentaje):
            print(str(valorPorcentaje)+"%"+", cantImagenesAgregadas: "+str(i*3))
            porcentaje=valorPorcentaje
    return featureBase

def probDePixelDeADistancia(im, x, y, dx, dy, mascara):
    nx = x + dx[mascara]
    ny = y + dy[mascara]
    validos = (nx >= 0) & (nx < im.shape[1]) & (ny >= 0) & (ny < im.shape[0])
    nx, ny = nx[validos], ny[validos]
    pixeles=im[ny, nx]
    indices = pixeles[:, 0] + pixeles[:, 1]*cantColoresPorCanal + pixeles[:, 2]*cantColoresPorCanal**2
    array = np.bincount(indices, minlength=cantColoresPorCanal**3).astype(np.uint32)
    return array, len(nx)

featureBase = crearFeatureBase()