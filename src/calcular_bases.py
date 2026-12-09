import argparse
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from .aumentador_de_imagenes import crear_imagenes_aumentadas
from .datasets import (
    CARPETAS_AUMENTADAS,
    DATASET_PREDETERMINADO,
    DATASETS,
    RUTA_FEATURE_BASES,
    archivos_dataset,
    carpeta_dataset,
    normalizar_dataset,
)
from .descriptores import (
    DIMENSION_DINOV2,
    calcular_autocorrelograma,
    calcular_correlograma,
    calcular_dinov2_lote,
    calcular_histograma,
)
from .preparacion_imagen import NUM_COLORES
from .progreso_bases import ProgresoBases
from .vecindad import DISTANCIAS_PREDETERMINADAS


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


def ruta_base(dataset, descriptor, *, raiz=Path("."), distancias=DISTANCIAS_PREDETERMINADAS):
    sufijo = _configurar_descriptores(distancias)[descriptor][0]
    return raiz / RUTA_FEATURE_BASES / normalizar_dataset(dataset) / f"featureBase{sufijo}.npy"


def abrir_base(archivo, cantidad, ultima_modificacion, *, mmap_mode="r"):
    if archivo.stat().st_mtime_ns < ultima_modificacion:
        raise ValueError(f"Base desactualizada: {archivo}")
    base = np.load(archivo, mmap_mode=mmap_mode)
    if base.ndim == 0 or len(base) != cantidad:
        raise ValueError(f"La cantidad de filas no coincide con el catálogo: {archivo}")
    return base


def _cargar_o_crear_base(
    nombre,
    sufijo,
    calcular_descriptores,
    forma,
    dtype,
    *,
    carpetaBases,
    imagenes,
    ultimaModificacion,
    mmap_mode,
    progreso,
):
    progreso.verificar(nombre)
    archivo = carpetaBases / f"featureBase{sufijo}.npy"
    formaCompleta = (len(imagenes), *forma)
    try:
        base = abrir_base(archivo, len(imagenes), ultimaModificacion, mmap_mode=mmap_mode)
        if base.shape == formaCompleta and base.dtype == dtype:
            progreso.lista(nombre, cache=True)
            return base
        del base
    except (FileNotFoundError, ValueError):
        pass

    progreso.calcular(nombre)
    # Escribe por filas para que Fashion pueda indexarse sin una matriz de varios GB en RAM.
    with tempfile.NamedTemporaryFile(dir=carpetaBases, suffix=".npy", delete=False) as temporal:
        ruta_temporal = temporal.name
    try:
        _escribir_base(
            ruta_temporal, formaCompleta, dtype, calcular_descriptores, imagenes, nombre, progreso
        )
        os.replace(ruta_temporal, archivo)
    finally:
        if os.path.exists(ruta_temporal):
            os.unlink(ruta_temporal)
    base = np.load(archivo, mmap_mode=mmap_mode)
    progreso.lista(nombre)
    return base


def _escribir_base(ruta, forma, dtype, calcular_descriptores, imagenes, nombre, progreso):
    featureBase = np.lib.format.open_memmap(ruta, mode="w+", dtype=dtype, shape=forma)
    try:
        for numero, feature in enumerate(calcular_descriptores(imagenes), 1):
            featureBase[numero - 1] = feature
            progreso.avanzar(nombre, numero)
        progreso.guardar(nombre)
        featureBase.flush()
    finally:
        del featureBase


def _seleccionar_dataset(dataset, transformacion):
    if dataset is not None and transformacion is not None:
        raise ValueError("Elegí dataset o transformación.")
    if transformacion is not None:
        transformacion = normalizar_dataset(transformacion)
        if transformacion not in CARPETAS_AUMENTADAS:
            raise ValueError(f"Transformación desconocida: {transformacion!r}")
        return transformacion
    return DATASET_PREDETERMINADO if dataset is None else normalizar_dataset(dataset)


def cargar_bases(
    procesos=None,
    *,
    distancias=None,
    dataset=None,
    transformacion=None,
    descriptor=None,
):
    """Devuelve las matrices de un solo catálogo, con Paletas como opción predeterminada."""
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

    dataset = _seleccionar_dataset(dataset, transformacion)
    imagenes, ultimaModificacion = archivos_dataset(carpeta_dataset(dataset))
    if not imagenes:
        raise ValueError(f"El dataset {dataset} está vacío.")

    carpetaBases = RUTA_FEATURE_BASES / dataset
    carpetaBases.mkdir(parents=True, exist_ok=True)
    procesos = min(procesos, max(1, len(imagenes)))
    cargarBase = partial(
        _cargar_o_crear_base,
        carpetaBases=carpetaBases,
        imagenes=imagenes,
        ultimaModificacion=ultimaModificacion,
        mmap_mode="r" if dataset == "fashion" else None,
    )
    seleccion = DESCRIPTORES if descriptor is None else (descriptor,)
    clasicos = tuple(nombre for nombre in seleccion if nombre != "dinov2")

    with ProgresoBases(dataset, seleccion, len(imagenes)) as progreso:
        def cargar_seleccion(nombres, executor=None):
            registro = _configurar_descriptores(
                distancias, executor=executor, procesos=procesos
            )
            return tuple(
                cargarBase(nombre, *registro[nombre], progreso=progreso) for nombre in nombres
            )

        if procesos > 1 and clasicos:
            # El panel se refresca en un hilo. Spawn evita heredar sus locks en los workers.
            with ProcessPoolExecutor(
                max_workers=procesos, mp_context=get_context("spawn")
            ) as executor:
                bases = cargar_seleccion(clasicos, executor)
        else:
            bases = cargar_seleccion(clasicos)
        if "dinov2" in seleccion:
            bases += cargar_seleccion(("dinov2",))
        return bases


def calcular_bases(
    procesos=None,
    *,
    distancias=None,
    dataset=None,
    transformacion=None,
    descriptor=None,
):
    """Calcula o reutiliza las bases de todos los catálogos, o de uno específico."""
    if dataset is None and transformacion is None:
        seleccion = DATASETS
    else:
        seleccion = (_seleccionar_dataset(dataset, transformacion),)
    for nombre in seleccion:
        carpeta = carpeta_dataset(nombre)
        if nombre in CARPETAS_AUMENTADAS and not carpeta.is_dir():
            print(f"Creando imágenes aumentadas para {nombre}...")
            crear_imagenes_aumentadas(nombre, procesos=procesos)
        cargar_bases(
            procesos=procesos,
            distancias=distancias,
            dataset=nombre,
            descriptor=descriptor,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Calcula o reutiliza las bases de características de los datasets."
    )
    parser.add_argument(
        "--procesos",
        type=int,
        metavar="N",
        help="procesos para aumentar imágenes y crear las bases clásicas (por defecto: hasta 4; 1: secuencial)",
    )
    parser.add_argument(
        "--dataset",
        type=normalizar_dataset,
        choices=DATASETS,
        help="limita el cálculo a un catálogo (por defecto: hue, paletas y fashion)",
    )
    parser.add_argument(
        "--descriptor",
        choices=DESCRIPTORES,
        help="genera solo el descriptor elegido; por defecto genera los cuatro, incluido DINOv2",
    )
    args = parser.parse_args(argv)
    if args.procesos is not None and args.procesos < 1:
        parser.error("--procesos debe ser al menos 1")
    calcular_bases(
        procesos=args.procesos,
        dataset=args.dataset,
        descriptor=args.descriptor,
    )


if __name__ == "__main__":
    main()
