import argparse
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched
from pathlib import Path

import cv2
import numpy as np

from .aumentador_de_imagenes import (
    CARPETAS_AUMENTADAS,
    TRANSFORMACION_PREDETERMINADA,
    crear_imagenes_aumentadas,
)
from .descriptores import (
    DIMENSION_DINOV2,
    calcular_autocorrelograma,
    calcular_correlograma,
    calcular_dinov2_lote,
    calcular_histograma,
)
from .preparacion_imagen import NUM_COLORES
from .vecindad import DISTANCIAS_PREDETERMINADAS

RUTA_FEATURE_BASES = Path("bin/featurebases")


def _leer_imagen(ruta):
    imagen = cv2.imread(str(ruta))
    if imagen is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta}")
    return imagen


def _calcular_desde_archivo(calcularFeature, ruta):
    return calcularFeature(_leer_imagen(ruta))


def _calcular_descriptores(calcularFeature, imagenes, executor, procesos):
    calcular = partial(_calcular_desde_archivo, calcularFeature)
    if executor is None:
        yield from map(calcular, imagenes)
        return

    # Acota la cantidad de tareas y resultados pendientes.
    for lote in batched(imagenes, 4 * procesos):
        yield from executor.map(calcular, lote)


def _calcular_base_dinov2(imagenes):
    for lote in batched(imagenes, 16):
        yield from calcular_dinov2_lote([_leer_imagen(ruta) for ruta in lote])


def _configurar_descriptores(
    distancias=DISTANCIAS_PREDETERMINADAS, *, executor=None, procesos=1
):
    sufijoDistancias = ""
    if distancias != DISTANCIAS_PREDETERMINADAS:
        sufijoDistancias = "_d" + "-".join(str(d) for d in distancias)

    por_imagen = partial(_calcular_descriptores, executor=executor, procesos=procesos)
    return {
        "correlograma": (
            sufijoDistancias,
            partial(por_imagen, partial(calcular_correlograma, distancias=distancias)),
            (len(distancias), NUM_COLORES, NUM_COLORES),
            np.float32,
        ),
        "autocorrelograma": (
            "Autocorrelograma" + sufijoDistancias,
            partial(
                por_imagen, partial(calcular_autocorrelograma, distancias=distancias)
            ),
            (len(distancias), NUM_COLORES),
            np.float32,
        ),
        "histograma": (
            "Histograma",
            partial(por_imagen, calcular_histograma),
            (NUM_COLORES,),
            np.uint32,
        ),
        "dinov2": ("DINOv2", _calcular_base_dinov2, (DIMENSION_DINOV2,), np.float32),
    }


DESCRIPTORES = tuple(_configurar_descriptores())


def _cargar_o_crear_base(
    sufijo,
    calcular_descriptores,
    forma,
    dtype,
    *,
    carpetaBases,
    imagenes,
    ultimaModificacion,
):
    archivo = carpetaBases / f"featureBase{sufijo}.npy"
    formaCompleta = (len(imagenes), *forma)
    try:
        if archivo.stat().st_mtime_ns >= ultimaModificacion:
            base = np.load(archivo)
            if base.shape == formaCompleta:
                return base
    except FileNotFoundError:
        pass

    print(f"Creando {archivo}...")
    featureBase = np.empty(formaCompleta, dtype=dtype)
    tiempoInicio = time.monotonic()
    porcentajeAnterior = 0
    resultados = calcular_descriptores(imagenes)
    for numero, feature in enumerate(resultados, 1):
        featureBase[numero - 1] = feature

        avance = numero / len(imagenes)
        porcentaje = int(avance * 100)
        if porcentaje > porcentajeAnterior:
            minutosRestantes = (time.monotonic() - tiempoInicio) * (1 / avance - 1) / 60
            print(
                f"{porcentaje}%, cantImagenesAgregadas: {numero}, "
                f"tiempo estimado restante: {minutosRestantes:.2f} minutos"
            )
            porcentajeAnterior = porcentaje

    # Un save más fancy
    temporal = tempfile.NamedTemporaryFile(
        dir=carpetaBases, suffix=".npy", delete=False
    )
    try:
        with temporal:
            np.save(temporal, featureBase)
        os.replace(temporal.name, archivo)
    finally:
        if os.path.exists(temporal.name):
            os.unlink(temporal.name)
    return featureBase


def cargar_bases(
    procesos=None,
    *,
    distancias=None,
    transformacion=TRANSFORMACION_PREDETERMINADA,
    descriptor=None,
):
    if descriptor is not None and descriptor not in DESCRIPTORES:
        raise ValueError(f"Descriptor desconocido: {descriptor!r}")
    distancias = DISTANCIAS_PREDETERMINADAS if distancias is None else tuple(distancias)
    if not distancias or any(
        not isinstance(d, (int, np.integer)) or d < 1 for d in distancias
    ):
        raise ValueError("distancias debe contener enteros positivos")

    if procesos is None:
        procesos = min(4, os.cpu_count() or 1)
    if procesos < 1:
        raise ValueError("procesos debe ser al menos 1")

    with os.scandir(CARPETAS_AUMENTADAS[transformacion]) as entradas:
        archivos = [
            (Path(e.path), e.stat().st_mtime_ns) for e in entradas if e.is_file()
        ]
    imagenes = [ruta for ruta, _ in archivos]
    ultimaModificacion = max((fecha for _, fecha in archivos), default=0)

    carpetaBases = RUTA_FEATURE_BASES / transformacion
    carpetaBases.mkdir(parents=True, exist_ok=True)
    procesos = min(procesos, max(1, len(imagenes)))
    cargarBase = partial(
        _cargar_o_crear_base,
        carpetaBases=carpetaBases,
        imagenes=imagenes,
        ultimaModificacion=ultimaModificacion,
    )
    seleccion = (
        tuple(nombre for nombre in DESCRIPTORES if nombre != "dinov2")
        if descriptor is None
        else (descriptor,)
    )

    def cargar_seleccion(executor=None):
        registro = _configurar_descriptores(
            distancias, executor=executor, procesos=procesos
        )
        return tuple(cargarBase(*registro[nombre]) for nombre in seleccion)

    if procesos == 1 or descriptor == "dinov2":
        return cargar_seleccion()

    with ProcessPoolExecutor(max_workers=procesos) as executor:
        return cargar_seleccion(executor)


def main(
    procesos=None,
    *,
    distancias=None,
    transformacion=TRANSFORMACION_PREDETERMINADA,
    descriptor=None,
):
    if not Path(CARPETAS_AUMENTADAS[transformacion]).is_dir():
        print("Creando imagenes aumentadas...")
        crear_imagenes_aumentadas(transformacion, procesos=procesos)
    cargar_bases(
        procesos=procesos,
        distancias=distancias,
        transformacion=transformacion,
        descriptor=descriptor,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Crea o carga las bases de caracteristicas."
    )
    parser.add_argument(
        "--procesos",
        type=int,
        metavar="N",
        help="procesos para aumentar imágenes y crear las bases clásicas (por defecto: hasta 4; 1: secuencial)",
    )
    parser.add_argument(
        "--transformacion",
        choices=CARPETAS_AUMENTADAS,
        default=TRANSFORMACION_PREDETERMINADA,
        help="transformación de las imágenes y subcarpeta de bin/featurebases (por defecto: %(default)s)",
    )
    parser.add_argument(
        "--descriptor",
        choices=DESCRIPTORES,
        help="genera solo el descriptor elegido; por defecto genera los tres clásicos",
    )
    args = parser.parse_args()
    if args.procesos is not None and args.procesos < 1:
        parser.error("--procesos debe ser al menos 1")
    main(
        procesos=args.procesos,
        transformacion=args.transformacion,
        descriptor=args.descriptor,
    )
