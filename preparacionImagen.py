import cv2
import numpy as np

cantColoresPorCanal = 4
valCol = np.linspace(0, 255, cantColoresPorCanal + 1)[1:].astype(np.uint8)
n = cantColoresPorCanal
n_col = n**3


def histograma(imagen, cantColoresPorCanal):
    """Cuenta los pixeles de cada color cuantizado."""
    cantidadColores = cantColoresPorCanal**3
    conteos, _ = np.histogram(
        imagen, bins=cantidadColores, range=(-0.5, cantidadColores - 0.5)
    )
    return conteos


def prepararImagen(imagen):
    """Cuantiza una imagen BGR y devuelve los indices, conteos y dimensiones."""
    im = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    im = np.digitize(im, valCol, right=True)
    # (alto, ancho), un índice de color por píxel
    idx = im[:, :, 0] + im[:, :, 1] * n + im[:, :, 2] * n**2
    conteos = histograma(idx, cantColoresPorCanal)
    alto, ancho = idx.shape
    return idx, conteos, alto, ancho
