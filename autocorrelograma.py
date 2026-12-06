import numpy as np

from preparacionImagen import n_col, prepararImagen
from vecindad import paresVecinos


def calcularFeatureDeImagenAutoCor(imagen, distancias):
    """Calcula el autocorrelograma de una imagen BGR."""
    idx, histogramaImagen, alto, ancho = prepararImagen(imagen)
    return calcularAutocorrelograma(idx, histogramaImagen, alto, ancho, distancias)


def calcularAutocorrelograma(idx, histogramaImagen, alto, ancho, distancias):
    votos = np.zeros((len(distancias), n_col), dtype=np.int64)

    for i, distancia in enumerate(distancias):
        for centro, vecino in paresVecinos(idx, alto, ancho, distancia):
            coincidencias = centro[centro == vecino]
            votos[i] += np.bincount(coincidencias, minlength=n_col)

    # Cada coincidencia aporta un voto en cada dirección al mismo color.
    votos *= 2
    denominador = 8 * np.asarray(distancias)[:, None] * histogramaImagen
    resultado = np.zeros(votos.shape, dtype=np.float32)
    np.divide(votos, denominador, out=resultado, where=denominador != 0)
    return resultado
