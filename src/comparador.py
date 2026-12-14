from functools import partial

import numpy as np

from .descriptores import (
    DISTANCIAS_PREDETERMINADAS,
    calcular_autocorrelograma,
    calcular_correlograma,
    calcular_dinov2,
    calcular_histograma,
)


def d1(f1, f2):
    return np.sum(np.abs(f1 - f2) / (1.0 + f1 + f2), axis=1)


def distancia_hellinger(f1, f2):
    return 0.5 * np.sum((np.sqrt(f1) - np.sqrt(f2)) ** 2, axis=1)


def distancia_coseno(f1, f2):
    # Ya están normalizados
    return np.clip(1 - f2 @ f1, 0.0, 2.0)


def calcular_distancias(featureImagen, featureBase, f_comp=d1):
    if len(featureBase) == 0:
        return np.empty(0)

    vec_imagen = featureImagen.ravel().astype(np.float32, copy=False)
    vec_de_base = featureBase.reshape(len(featureBase), -1)
    vec_distancias = np.empty(len(vec_de_base))

    filas_por_lote = 12
    for inicio in range(0, len(vec_de_base), filas_por_lote):
        fin = inicio + filas_por_lote
        bloque = vec_de_base[inicio:fin].astype(np.float32, copy=False)
        vec_distancias[inicio:fin] = f_comp(vec_imagen, bloque)
    return vec_distancias


def ordenar_resultados(vec_distancias, nombresImagenes=None, top_k=10):
    indices = np.argsort(vec_distancias)[:top_k]
    return [
        (
            nombresImagenes[i] if nombresImagenes is not None else i,
            float(vec_distancias[i]),
        )
        for i in indices
    ]


def comparador(featureImagen, featureBase, nombresImagenes=None, top_k=10, f_comp=d1):
    distancias = calcular_distancias(featureImagen, featureBase, f_comp)
    return ordenar_resultados(distancias, nombresImagenes, top_k)


def operaciones_descriptor(descriptor, distancias=DISTANCIAS_PREDETERMINADAS):
    descriptores = {
        "autocorrelograma": (
            partial(calcular_autocorrelograma, distancias=distancias),
            distancia_hellinger,
        ),
        "correlograma": (
            partial(calcular_correlograma, distancias=distancias),
            distancia_hellinger,
        ),
        "histograma": (calcular_histograma, d1),
        "dinov2": (calcular_dinov2, distancia_coseno),
    }
    return descriptores[descriptor]


def query(
    imagen,
    base,
    descriptor="autocorrelograma",
    distancias=DISTANCIAS_PREDETERMINADAS,
    dbNames=None,
    *,
    top_k=10,
):
    """Busca los descriptores más cercanos al de la imagen, por distancia."""
    calcular, distancia = operaciones_descriptor(descriptor, distancias)
    return comparador(
        calcular(imagen), base, nombresImagenes=dbNames, top_k=top_k, f_comp=distancia
    )


def rank(
    queryName, imagen, dbNames, base, descriptor, distancias=DISTANCIAS_PREDETERMINADAS
):
    """Devuelve rank(Q), la posición de la query que esperábamos ver"""
    results = query(
        imagen, base, descriptor, distancias=distancias, dbNames=dbNames, top_k=None
    )
    for puesto, (nombre, _) in enumerate(results, start=1):
        if nombre == queryName:
            return puesto
    return None


def r_measure(ranks):
    """Devuelve la suma sobre todas las queries, el rango de la rta correcta."""
    assert len(ranks) != 0, "ranks tiene que ser > 0"
    return np.sum(ranks)


def avg_r_measure(ranks):
    """r-measure dividido por el número de queries q"""
    assert len(ranks) != 0, "ranks tiene que ser > 0"
    return r_measure(ranks) / len(ranks)


def p1_measure(ranks):
    assert len(ranks) != 0, "ranks tiene que ser > 0"
    return np.sum(1 / ranks)


def avg_p1_measure(ranks):
    assert len(ranks) != 0, "ranks tiene que ser > 0"
    return p1_measure(ranks) / len(ranks)
