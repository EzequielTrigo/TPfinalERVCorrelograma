import numpy as np
from preparacionImagen import n_col, prepararImagen

distancias = [1, 10, 20, 40]


def calcularFeatureDeImagenCor(imagen):
    "toma imagen en cv2 BGR y devuelve el feature de correlograma"
    idx, histogramaImagen, alto, ancho = prepararImagen(imagen)
    featureImagen = np.zeros((len(distancias), n_col, n_col), dtype=np.float32)
    for i, distancia in enumerate(distancias):
        resultado = calcularFeaturesDeDistanciaCor(
            idx, histogramaImagen, alto, ancho, distancia
        )
        featureImagen[i] = resultado
    return featureImagen


def calcularFeaturesDeDistanciaCor(idx, histogramaImagen, alto, ancho, distancia):
    dx, dy = np.mgrid[-distancia : distancia + 1, -distancia : distancia + 1]
    mascara = np.maximum(np.abs(dx), np.abs(dy)) == distancia

    votos = np.zeros(
        n_col * n_col, dtype=np.int64
    )  # [color centro, color vecino] aplanado
    for ox, oy in zip(dx[mascara], dy[mascara]):
        x0, x1 = max(0, -ox), min(ancho, ancho - ox)
        y0, y1 = max(0, -oy), min(alto, alto - oy)
        if x0 >= x1 or y0 >= y1:  # offset fuera de la imagen
            continue
        centro = idx[y0:y1, x0:x1]
        vecino = idx[y0 + oy : y1 + oy, x0 + ox : x1 + ox]
        votos += np.bincount((centro * n_col + vecino).ravel(), minlength=n_col * n_col)
    votos = votos.reshape(n_col, n_col)
    dominador = histogramaImagen[:, None] * 8 * distancia
    resultado = np.zeros_like(votos, dtype=np.float32)
    np.divide(votos, dominador, out=resultado, where=dominador != 0)
    return resultado
