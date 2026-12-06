import numpy as np

from preparacionImagen import n_col, prepararImagen
from vecindad import paresVecinos


def calcularFeatureDeImagenCor(imagen, distancias):
    """Calcula el correlograma de una imagen BGR."""
    idx, histogramaImagen, alto, ancho = prepararImagen(imagen)
    return calcularCorrelograma(idx, histogramaImagen, alto, ancho, distancias)


def calcularCorrelograma(idx, histogramaImagen, alto, ancho, distancias):
    votos = np.zeros((len(distancias), n_col * n_col), dtype=np.int64)

    centros = idx * n_col
    for i, distancia in enumerate(distancias):
        for centro, vecino in paresVecinos(idx, alto, ancho, distancia, centros=centros):
            paresDeColor = (centro + vecino).ravel()
            votos[i] += np.bincount(paresDeColor, minlength=n_col * n_col)

    votos = votos.reshape(len(distancias), n_col, n_col)
    # Invertir la dirección del par intercambia el color central y el vecino.
    votos = votos + votos.swapaxes(1, 2)
    denominador = (
        8 * np.asarray(distancias)[:, None, None] * histogramaImagen[None, :, None]
    )
    resultado = np.zeros(votos.shape, dtype=np.float32)
    np.divide(votos, denominador, out=resultado, where=denominador != 0)
    return resultado
