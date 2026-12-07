import numpy as np

from .preparacion_imagen import NUM_COLORES, preparar_imagen
from .vecindad import DISTANCIAS_PREDETERMINADAS, pares_vecinos


def calcular_correlograma(imagen, distancias=DISTANCIAS_PREDETERMINADAS):
    """Calcula el correlograma de una imagen BGR."""
    idx, conteos, alto, ancho = preparar_imagen(imagen)
    votos = np.zeros((len(distancias), NUM_COLORES * NUM_COLORES), dtype=np.int64)

    centros = idx * NUM_COLORES
    for i, distancia in enumerate(distancias):
        for centro, vecino in pares_vecinos(idx, alto, ancho, distancia, centros=centros):
            pares_de_color = (centro + vecino).ravel()
            votos[i] += np.bincount(pares_de_color, minlength=NUM_COLORES * NUM_COLORES)

    votos = votos.reshape(len(distancias), NUM_COLORES, NUM_COLORES)
    # Invertir la dirección del par intercambia el color central y el vecino.
    votos = votos + votos.swapaxes(1, 2)
    denominador = (
        8 * np.asarray(distancias)[:, None, None] * conteos[None, :, None]
    )
    resultado = np.zeros(votos.shape, dtype=np.float32)
    np.divide(votos, denominador, out=resultado, where=denominador != 0)
    return resultado


def calcular_autocorrelograma(imagen, distancias=DISTANCIAS_PREDETERMINADAS):
    """Calcula el autocorrelograma de una imagen BGR."""
    idx, conteos, alto, ancho = preparar_imagen(imagen)
    votos = np.zeros((len(distancias), NUM_COLORES), dtype=np.int64)

    for i, distancia in enumerate(distancias):
        for centro, vecino in pares_vecinos(idx, alto, ancho, distancia):
            coincidencias = centro[centro == vecino]
            votos[i] += np.bincount(coincidencias, minlength=NUM_COLORES)

    # Cada coincidencia aporta un voto en cada dirección al mismo color.
    votos *= 2
    denominador = 8 * np.asarray(distancias)[:, None] * conteos
    resultado = np.zeros(votos.shape, dtype=np.float32)
    np.divide(votos, denominador, out=resultado, where=denominador != 0)
    return resultado


def calcular_histograma(imagen):
    """Recibe una imagen BGR y devuelve el histograma de colores."""
    _, conteos, _, _ = preparar_imagen(imagen)
    return conteos.astype(np.uint32)
