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
def crearFeatureBaseAutocorrelograma():
    n = cantColoresPorCanal
    n_col = n**3
    featureBase = np.zeros((len(imagenes), len(distancias), n_col), dtype=np.float32)
    porcentaje = 0
    tiempoInicio = time.time()
    for numeroDeImagen, imagen in enumerate(imagenes, 1):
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
            cantValidos = np.zeros(n_col, dtype=np.int64)      # vecinos válidos por color de centro
            for ox, oy in zip(dx[mascara], dy[mascara]):
                x0, x1 = max(0, -ox), min(ancho, ancho - ox)
                y0, y1 = max(0, -oy), min(alto, alto - oy)
                if x0 >= x1 or y0 >= y1:                        # offset fuera de la imagen
                    continue
                centro = idx[y0:y1, x0:x1]
                vecino = idx[y0+oy:y1+oy, x0+ox:x1+ox]
                mascara = centro==vecino
                matrizCombinada = centro*n_col + vecino
                arrayCombinadoRavel = matrizCombinada.ravel()[mascara.ravel()]
                votos += np.bincount(arrayCombinadoRavel, minlength=n_col*n_col)
                cantValidos += np.bincount(centro.ravel(), minlength=n_col)

            votos = np.diag(votos.reshape(n_col, n_col))  # solo nos interesan los vecinos del mismo color

            np.divide(votos, histogramaImagen*8*distancia, out=featureBase[numeroDeImagen-1, i], where=histogramaImagen != 0)

        valorPorcentaje = (numeroDeImagen/len(imagenes)*100)//1
        #print("Procesando imagenes: " + str(numeroDeImagen))
        if valorPorcentaje > porcentaje:
            tiempoTranscurrido = time.time() - tiempoInicio
            tiempoEstimadoTotal = tiempoTranscurrido / (numeroDeImagen / len(imagenes))
            tiempoRestante = tiempoEstimadoTotal - tiempoTranscurrido
            print(str(valorPorcentaje) + "%" + ", cantImagenesAgregadas: " + str(numeroDeImagen)+ ", tiempo estimado restante: " + f"{int(tiempoRestante)/60:2f}" + " minutos")
            porcentaje = valorPorcentaje
    return featureBase

def crearYguardarFeatureBaseAutocorrelograma():
    featureBase = crearFeatureBaseAutocorrelograma()
    np.save("featureBaseAutocorrelograma.npy", featureBase)

def cargarFeatureBaseAutocorrelograma():
    try:
        featureBase = np.load("featureBaseAutocorrelograma.npy")
        return featureBase
    except FileNotFoundError:
        print("Archivo no encontrado")
        return None

crearYguardarFeatureBaseAutocorrelograma()