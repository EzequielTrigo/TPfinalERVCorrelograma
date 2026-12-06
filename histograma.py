import numpy as np

from preparacionImagen import prepararImagen


def calcularFeatureDeImagenHistograma(imagen):
    """Recibe una imagen BGR y devuelve el histograma de colores."""
    _, conteos, _, _ = prepararImagen(imagen)
    return conteos.astype(np.uint32)
