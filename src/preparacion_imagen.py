import cv2
import numpy as np

NIVELES_POR_CANAL = 4
LIMITES_DE_COLOR = np.linspace(0, 255, NIVELES_POR_CANAL + 1)[1:].astype(np.uint8)
NUM_COLORES = NIVELES_POR_CANAL**3


def _contar_colores(imagen):
    """Cuenta los píxeles de cada color cuantizado."""
    conteos, _ = np.histogram(
        imagen, bins=NUM_COLORES, range=(-0.5, NUM_COLORES - 0.5)
    )
    return conteos

def reescalarImage(imagen, minSize=200):
    """Reescala la imagen manteniendo la relación de aspecto."""
    alto, ancho = imagen.shape[:2]
    if min(alto, ancho) == minSize:
        return imagen
    factor = minSize / min(alto, ancho)
    nuevoAlto = int(alto * factor)
    nuevoAncho = int(ancho * factor)
    return cv2.resize(imagen, (nuevoAncho, nuevoAlto), interpolation=cv2.INTER_AREA)

def preparar_imagen(imagen):
    """Cuantiza una imagen BGR y devuelve los índices, conteos y dimensiones."""
    im = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    im = reescalarImage(im)
    im = np.digitize(im, LIMITES_DE_COLOR, right=True)
    # (alto, ancho), un índice de color por píxel
    idx = (
        im[:, :, 0]
        + im[:, :, 1] * NIVELES_POR_CANAL
        + im[:, :, 2] * NIVELES_POR_CANAL**2
    )
    conteos = _contar_colores(idx)
    alto, ancho = idx.shape
    return idx, conteos, alto, ancho
