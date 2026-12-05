import os
import cv2
import pandas as pd
from skimage import color
import numpy as np
from histograma import histograma
import time

carpetaAumentadas = "./imagenesAumentadas/"

imagenes = os.listdir(carpetaAumentadas)

cantColoresPorCanal = 4
distancias = [1, 10, 20, 40]
valCol = np.linspace(0,255,cantColoresPorCanal+1)[1:].astype(np.uint8)
colores = [[r,g,b] for r in range(cantColoresPorCanal) for g in range(cantColoresPorCanal) for b in range(cantColoresPorCanal) ]
#64*4*64=16384

def crearFeatureBase():
    n = cantColoresPorCanal
    n_col = n**3
    featureBase = np.zeros((len(imagenes), len(distancias), n_col, n_col), dtype=np.float32)
    porcentaje = 0
    tiempoInicio = time.time()
    for numeroDeIm, imagen in enumerate(imagenes, 1):
        im = cv2.imread(carpetaAumentadas + imagen)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = np.digitize(im, valCol, right=True)
        idx = im[:,:,0] + im[:,:,1]*n + im[:,:,2]*n**2     # (alto, ancho), un índice de color por píxel
        histogramaImagen = histograma(idx, cantColoresPorCanal)
        alto, ancho = idx.shape

        for i, distancia in enumerate(distancias):
            dx, dy = np.mgrid[-distancia:distancia+1, -distancia:distancia+1]
            mascara = np.maximum(np.abs(dx), np.abs(dy)) == distancia

            votos = np.zeros(n_col * n_col, dtype=np.int64)    # [color centro, color vecino] aplanado
            for ox, oy in zip(dx[mascara], dy[mascara]):
                x0, x1 = max(0, -ox), min(ancho, ancho - ox)
                y0, y1 = max(0, -oy), min(alto, alto - oy)
                if x0 >= x1 or y0 >= y1:                        # offset fuera de la imagen
                    continue
                centro = idx[y0:y1, x0:x1]
                vecino = idx[y0+oy:y1+oy, x0+ox:x1+ox]
                votos += np.bincount((centro*n_col + vecino).ravel(), minlength=n_col*n_col)
            votos = votos.reshape(n_col, n_col)
            dominador = histogramaImagen[:, None]*8*distancia
            np.divide(votos, dominador, out=featureBase[numeroDeIm-1, i], where=dominador != 0)

        valorPorcentaje = (numeroDeIm/len(imagenes)*100)//1
        #print("Procesando imagenes: " + str(numeroDeIm))
        if valorPorcentaje > porcentaje:
            tiempoTranscurrido = time.time() - tiempoInicio
            tiempoEstimadoTotal = tiempoTranscurrido / (numeroDeIm / len(imagenes))
            tiempoRestante = tiempoEstimadoTotal - tiempoTranscurrido
            print(str(valorPorcentaje) + "%" + ", cantImagenesAgregadas: " + str(numeroDeIm)+ ", tiempo estimado restante: " + f"{int(tiempoRestante)/60:2f}" + " minutos")
            porcentaje = valorPorcentaje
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

def crearYguardarFeatureBaseCorrelograma():
    featureBase = crearFeatureBase()
    np.save("featureBase.npy", featureBase)

def cargarFeatureBaseCorrelograma():
    try:
        featureBase = np.load("featureBase.npy")
        return featureBase
    except FileNotFoundError:
        print("Archivo no encontrado")
        return None     

crearYguardarFeatureBaseCorrelograma()