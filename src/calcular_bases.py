import argparse
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from filelock import FileLock

from .aumentador_de_imagenes import crear_imagenes_aumentadas
from .datasets import (
    CARPETAS_AUMENTADAS,
    DATASET_PREDETERMINADO,
    DATASETS,
    RUTA_FEATURE_BASES,
    carpeta_dataset,
    inventario_dataset,
    normalizar_dataset,
)
from .descriptores import (
    DIMENSION_DINOV2,
    DISTANCIAS_PREDETERMINADAS,
    calcular_autocorrelograma,
    calcular_correlograma,
    calcular_dinov2_lote,
    calcular_histograma,
)
from .imagenes import NUM_COLORES
from .imagenes import leer_imagen as _leer_imagen
from .manifiesto_bases import firma_base, guardar_manifiesto, leer_manifiesto
from .progreso_bases import ProgresoBases

# Los archivos históricos sin sufijo corresponden a estas distancias.
_DISTANCIAS_BASES_SIN_SUFIJO = (1, 10, 20, 40)
_VERSION_CORRELOGRAMAS = "_lab_v3"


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
    if distancias != _DISTANCIAS_BASES_SIN_SUFIJO:
        sufijoDistancias = "_d" + "-".join(str(d) for d in distancias)

    por_imagen = partial(_calcular_descriptores, executor=executor, procesos=procesos)
    return {
        "correlograma": (
            _VERSION_CORRELOGRAMAS + sufijoDistancias,
            partial(por_imagen, partial(calcular_correlograma, distancias=distancias)),
            (len(distancias), NUM_COLORES, NUM_COLORES),
            np.float32,
        ),
        "autocorrelograma": (
            "Autocorrelograma" + _VERSION_CORRELOGRAMAS + sufijoDistancias,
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


def ruta_base(
    dataset, descriptor, *, raiz=Path("."), distancias=DISTANCIAS_PREDETERMINADAS
):
    sufijo = _configurar_descriptores(distancias)[descriptor][0]
    return (
        raiz
        / RUTA_FEATURE_BASES
        / normalizar_dataset(dataset)
        / f"featureBase{sufijo}.npy"
    )


def abrir_base(
    archivo, cantidad, ultima_modificacion, *, mmap_mode="r", registros=None
):
    estado = archivo.stat()
    firma = firma_base(estado)
    guardados = leer_manifiesto(archivo, firma)
    if guardados is not None and registros is not None:
        vigente = guardados == registros
    else:
        vigente = estado.st_mtime_ns >= ultima_modificacion
    if not vigente:
        raise ValueError(f"Base desactualizada: {archivo}")
    base = np.load(archivo, mmap_mode=mmap_mode)
    if firma_base(archivo.stat()) != firma:
        raise ValueError(
            f"La base cambió mientras se abría: {archivo}. Volvé a abrirla."
        )
    if (
        base.ndim == 0
        or len(base) != cantidad
        or (guardados is not None and len(guardados) != cantidad)
    ):
        raise ValueError(f"La cantidad de filas no coincide con el catálogo: {archivo}")
    return base


def _base_anterior(archivo, forma, dtype, registros, ultima_modificacion):
    try:
        estado = archivo.stat()
        firma = firma_base(estado)
        guardados = leer_manifiesto(archivo, firma)
        base = np.load(archivo, mmap_mode="r")
    except (EOFError, OSError, ValueError):
        return None, None, []
    if base.ndim == 0 or base.shape[1:] != forma or base.dtype != dtype:
        return None, None, []
    if guardados is None:
        if len(base) != len(registros) or estado.st_mtime_ns < ultima_modificacion:
            return None, None, []
        guardar_manifiesto(archivo, {firma: registros})
        guardados = registros
    if len(base) != len(guardados):
        return None, None, []
    return base, firma, guardados


def _cargar_o_crear_base(
    nombre,
    sufijo,
    calcular_descriptores,
    forma,
    dtype,
    *,
    carpetaBases,
    imagenes,
    registros,
    ultimaModificacion,
    mmap_mode,
    progreso,
):
    progreso.verificar(nombre)
    archivo = carpetaBases / f"featureBase{sufijo}.npy"
    with FileLock(f"{archivo}.lock"):
        anterior, firma_anterior, registros_anteriores = _base_anterior(
            archivo, forma, dtype, registros, ultimaModificacion
        )
        if anterior is not None and registros_anteriores == registros:
            progreso.lista(nombre, cache=True)
            return (
                anterior if mmap_mode == "r" else np.load(archivo, mmap_mode=mmap_mode)
            )

        filas_anteriores = {
            registro: i for i, registro in enumerate(registros_anteriores)
        }
        reutilizables = []
        pendientes = []
        for i, (ruta, registro) in enumerate(zip(imagenes, registros, strict=True)):
            if registro in filas_anteriores:
                reutilizables.append((i, filas_anteriores[registro]))
            else:
                pendientes.append((i, ruta))

        if reutilizables:
            progreso.copiar(nombre, len(reutilizables))
        with tempfile.NamedTemporaryFile(
            dir=carpetaBases, suffix=".npy", delete=False
        ) as temporal:
            ruta_temporal = Path(temporal.name)
        try:
            _escribir_base(
                ruta_temporal,
                (len(imagenes), *forma),
                dtype,
                calcular_descriptores,
                anterior,
                reutilizables,
                pendientes,
                nombre,
                progreso,
            )
            # Windows necesita que el proceso libere el mapeo antes de reemplazar la base.
            del anterior
            if inventario_dataset(imagenes[0].parent)[1] != registros:
                raise ValueError(
                    "El catálogo cambió durante el cálculo. Volvé a ejecutar el comando."
                )

            # El manifiesto describe ambas versiones hasta que se publique el .npy nuevo.
            generaciones = (
                {firma_anterior: registros_anteriores}
                if firma_anterior is not None
                else {}
            )
            generaciones[firma_base(ruta_temporal.stat())] = registros
            guardar_manifiesto(archivo, generaciones)
            os.replace(ruta_temporal, archivo)
        finally:
            ruta_temporal.unlink(missing_ok=True)
        base = np.load(archivo, mmap_mode=mmap_mode)
        progreso.lista(nombre)
        return base


def _escribir_base(
    ruta,
    forma,
    dtype,
    calcular_descriptores,
    anterior,
    reutilizables,
    pendientes,
    nombre,
    progreso,
):
    # Copia bloques acotados para que incluso el correlograma de Fashion pueda mapearse.
    featureBase = np.lib.format.open_memmap(ruta, mode="w+", dtype=dtype, shape=forma)
    try:
        for lote in batched(reutilizables, 128):
            destinos, origenes = zip(*lote)
            featureBase[list(destinos)] = anterior[list(origenes)]
        progreso.calcular(nombre, reutilizadas=len(reutilizables))
        features = calcular_descriptores([imagen for _, imagen in pendientes])
        for hechas, ((destino, _), feature) in enumerate(
            zip(pendientes, features, strict=True), start=len(reutilizables) + 1
        ):
            featureBase[destino] = feature
            progreso.avanzar(nombre, hechas)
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
    raiz=Path("."),
):
    """Devuelve las matrices de un catálogo en la raíz indicada (Paletas por defecto)."""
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

    raiz = Path(raiz)
    dataset = _seleccionar_dataset(dataset, transformacion)
    imagenes, registros, ultimaModificacion = inventario_dataset(
        carpeta_dataset(dataset, raiz)
    )
    if not imagenes:
        raise ValueError(f"El dataset {dataset} está vacío.")

    carpetaBases = raiz / RUTA_FEATURE_BASES / dataset
    carpetaBases.mkdir(parents=True, exist_ok=True)
    procesos = min(procesos, max(1, len(imagenes)))
    cargarBase = partial(
        _cargar_o_crear_base,
        carpetaBases=carpetaBases,
        imagenes=imagenes,
        registros=registros,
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
                cargarBase(nombre, *registro[nombre], progreso=progreso)
                for nombre in nombres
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
