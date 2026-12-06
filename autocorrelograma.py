import numpy as np
from preparacionImagen import n_col, prepararImagen

distancias = [1, 10, 20, 40]


def calcularFeatureDeImagenAutoCor(imagen):
    "toma imagen en cv2 BGR y devuelve el feature de autocorrelograma"
    idx, histogramaImagen, alto, ancho = prepararImagen(imagen)
    featureImagen = np.zeros((len(distancias), n_col), dtype=np.float32)
    for i, distancia in enumerate(distancias):
        resultado = calcularFeatureDeDistancia(
            idx, histogramaImagen, alto, ancho, distancia
        )
        featureImagen[i] = resultado
    return featureImagen


def calcularFeatureDeDistancia(idx, histogramaImagen, alto, ancho, distancia):
    dx, dy = np.mgrid[-distancia : distancia + 1, -distancia : distancia + 1]
    mascara = np.maximum(np.abs(dx), np.abs(dy)) == distancia

    votos = np.zeros(
        n_col * n_col, dtype=np.int64
    )  # [color centro, color vecino] aplanado
    cantValidos = np.zeros(n_col, dtype=np.int64)  # vecinos válidos por color de centro
    for ox, oy in zip(dx[mascara], dy[mascara]):
        x0, x1 = max(0, -ox), min(ancho, ancho - ox)
        y0, y1 = max(0, -oy), min(alto, alto - oy)
        if x0 >= x1 or y0 >= y1:  # offset fuera de la imagen
            continue
        centro = idx[y0:y1, x0:x1]
        vecino = idx[y0 + oy : y1 + oy, x0 + ox : x1 + ox]
        mascara = centro == vecino
        matrizCombinada = centro * n_col + vecino
        arrayCombinadoRavel = matrizCombinada.ravel()[mascara.ravel()]
        votos += np.bincount(arrayCombinadoRavel, minlength=n_col * n_col)
        cantValidos += np.bincount(centro.ravel(), minlength=n_col)

    votos = np.diag(
        votos.reshape(n_col, n_col)
    )  # solo nos interesan los vecinos del mismo color
    resultado = np.zeros(n_col, dtype=np.float32)
    np.divide(
        votos,
        histogramaImagen * 8 * distancia,
        out=resultado,
        where=histogramaImagen != 0,
    )
    return resultado
