import numpy as np

DISTANCIAS_PREDETERMINADAS = (1, 10, 20, 40)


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
