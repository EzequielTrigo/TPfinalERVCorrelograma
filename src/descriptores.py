from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .imagenes import NIVELES_POR_CANAL, NUM_COLORES, preparar_imagen, reescalarImage
from PIL import Image

DISTANCIAS_PREDETERMINADAS = (1, 4, 6, 8)

# Rangos de Lab de 8 bits de OpenCV. Los intervalos de a y b que contienen
# el neutro (128) abarcan también tintes leves de la iluminación.
_LIMITES_LAB = ((55, 115, 185), (105, 122, 150), (103, 122, 150))
_BINS_LAB = np.array([
    np.searchsorted(limites, np.arange(256)) for limites in _LIMITES_LAB
])

def _cuantizar_lab(imagen):
    lab = cv2.cvtColor(reescalarImage(imagen), cv2.COLOR_BGR2LAB)
    l, a, b = lab.transpose(2, 0, 1)
    return (
        _BINS_LAB[0, l] * NIVELES_POR_CANAL**2
        + _BINS_LAB[1, a] * NIVELES_POR_CANAL
        + _BINS_LAB[2, b]
    )


def _normalizador_correlograma(idx, distancias):
    conteos = np.bincount(idx.ravel(), minlength=NUM_COLORES)
    # Pondera la probabilidad condicional por la raíz de la frecuencia del color central.
    return 8 * np.asarray(distancias)[:, None] * np.sqrt(conteos * idx.size)


def pares_vecinos(idx, alto, ancho, distancia, *, centros=None):
    """Devuelve pares orientados, con centros opcionales precalculados."""
    if centros is None:
        centros = idx
    dx, dy = np.mgrid[-distancia : distancia + 1, -distancia : distancia + 1]
    borde = np.maximum(np.abs(dx), np.abs(dy)) == distancia
    mitad = (dy > 0) | ((dy == 0) & (dx > 0))
    validos = borde & mitad & (np.abs(dx) < ancho) & (dy < alto)

    for ox, oy in zip(dx[validos], dy[validos]):
        x0, x1 = max(0, -ox), min(ancho, ancho - ox)
        centro = centros[: alto - oy, x0:x1]
        vecino = idx[oy:alto, x0 + ox : x1 + ox]
        yield centro, vecino

def calcular_correlograma(imagen, distancias=DISTANCIAS_PREDETERMINADAS):
    """Calcula correlaciones espaciales ponderadas entre colores Lab de una imagen BGR."""
    idx = _cuantizar_lab(imagen)
    alto, ancho = idx.shape
    votos = np.zeros((len(distancias), NUM_COLORES * NUM_COLORES), dtype=np.int64)

    centros = idx * NUM_COLORES
    for i, distancia in enumerate(distancias):
        for centro, vecino in pares_vecinos(
            idx, alto, ancho, distancia, centros=centros
        ):
            pares_de_color = (centro + vecino).ravel()
            votos[i] += np.bincount(pares_de_color, minlength=NUM_COLORES * NUM_COLORES)

    votos = votos.reshape(len(distancias), NUM_COLORES, NUM_COLORES)
    # Invertir la dirección del par intercambia el color central y el vecino.
    votos = votos + votos.swapaxes(1, 2)
    denominador = _normalizador_correlograma(idx, distancias)[:, :, None]
    resultado = np.zeros(votos.shape, dtype=np.float32)
    np.divide(votos, denominador, out=resultado, where=denominador != 0)
    return resultado


def calcular_autocorrelograma(imagen, distancias=DISTANCIAS_PREDETERMINADAS):
    """Calcula correlaciones espaciales ponderadas entre píxeles del mismo color Lab."""
    idx = _cuantizar_lab(imagen)
    alto, ancho = idx.shape
    votos = np.zeros((len(distancias), NUM_COLORES), dtype=np.int64)

    for i, distancia in enumerate(distancias):
        for centro, vecino in pares_vecinos(idx, alto, ancho, distancia):
            coincidencias = centro[centro == vecino]
            votos[i] += np.bincount(coincidencias, minlength=NUM_COLORES)

    # Cada coincidencia aporta un voto en cada dirección al mismo color.
    votos *= 2
    denominador = _normalizador_correlograma(idx, distancias)
    resultado = np.zeros(votos.shape, dtype=np.float32)
    np.divide(votos, denominador, out=resultado, where=denominador != 0)
    return resultado


def calcular_histograma(imagen):
    """Recibe una imagen BGR y devuelve el histograma de colores."""
    _, conteos, _, _ = preparar_imagen(imagen)
    return conteos.astype(np.uint32)


# DINOv2


DIMENSION_DINOV2 = 384
_MODELO = "facebook/dinov2-small"
_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
_CACHE_MODELO = Path(__file__).resolve().parents[1] / "bin/modelos/huggingface"


@lru_cache(maxsize=1)
def _cargar_modelo():
    import torch
    from transformers import AutoImageProcessor, AutoModel


    opciones = {"revision": _REVISION, "cache_dir": _CACHE_MODELO}
    procesador = AutoImageProcessor.from_pretrained(_MODELO, use_fast=False, **opciones)
    modelo = AutoModel.from_pretrained(_MODELO, use_safetensors=True, **opciones)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return procesador, modelo.to(dispositivo).eval()


def calcular_dinov2_lote(imagenes):
    import torch
    from PIL import Image

    procesador, modelo = _cargar_modelo()

    # El procesador de Transformers anhela RGB.
    rgb = [
        Image.fromarray(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)) for imagen in imagenes
    ]
    entrada = procesador(images=rgb, return_tensors="pt").to(modelo.device)
    with torch.inference_mode():
        cls = modelo(**entrada).last_hidden_state[:, 0, :]
        vectores = torch.nn.functional.normalize(cls, dim=1)
    return vectores.cpu().numpy()

def visualizar_pca_dinov2(imagen):
    import torch
    import numpy as np
    from sklearn.decomposition import PCA
    from skimage.filters import threshold_otsu

    procesador, modelo = _cargar_modelo()
    rgb = Image.fromarray(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
    entrada = procesador(images=rgb, return_tensors="pt").to(modelo.device)
    with torch.inference_mode():
        tokens = modelo(**entrada).last_hidden_state

    # Extraemos los patches, descartando CLS y tokens de registro.
    cantidad_registros = getattr(modelo.config, "num_register_tokens", 0)
    patches = tokens[0, 1 + cantidad_registros:, :].cpu().numpy()

    # Calculamos las dimensiones de la grilla.
    patch_size = modelo.config.patch_size
    alto = entrada.pixel_values.shape[-2] // patch_size
    ancho = entrada.pixel_values.shape[-1] // patch_size

    # PCA sobre los patches.
    componentes = PCA(n_components=3).fit_transform(patches)
    componentes = componentes.reshape(alto, ancho, 3)

    # Normalizamos los componentes para formar una imagen RGB.
    minimo = componentes.min(axis=(0, 1), keepdims=True)
    maximo = componentes.max(axis=(0, 1), keepdims=True)

    rgb_pca = np.divide(
        componentes - minimo,
        maximo - minimo,
        out=np.zeros_like(componentes),
        where=(maximo - minimo) > 0
    )

    rgb_pca = (rgb_pca * 255).astype(np.uint8)

    # Segmentamos usando el primer componente.
    pc1 = componentes[..., 0]
    umbral = threshold_otsu(pc1)
    mascara = pc1 > umbral

    sin_fondo = rgb_pca.copy()
    sin_fondo[~mascara] = 0

    return rgb_pca, sin_fondo

def calcular_dinov2(imagen):
    return calcular_dinov2_lote((imagen,))[0]
