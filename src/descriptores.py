from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .imagenes import NUM_COLORES, preparar_imagen

DISTANCIAS_PREDETERMINADAS = (1, 4, 6, 8)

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
    """Calcula el correlograma de una imagen BGR."""
    idx, conteos, alto, ancho = preparar_imagen(imagen)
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
    denominador = 8 * np.asarray(distancias)[:, None, None] * conteos[None, :, None]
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


def calcular_dinov2(imagen):
    return calcular_dinov2_lote((imagen,))[0]
