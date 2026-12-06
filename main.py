import argparse
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched

import cv2
import numpy as np

import autocorrelograma
import correlograma
import histograma
from preparacionImagen import n_col

carpetaAumentadas = "./imagenesAumentadas/"


def calcularFeatureDesdeArchivo(calcularFeature, ruta):
    imagen = cv2.imread(ruta)
    if imagen is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta}")
    return calcularFeature(imagen)


def calcularFeatures(calcularFeature, imagenes, executor, tamanoLote):
    calcular = partial(calcularFeatureDesdeArchivo, calcularFeature)
    rutas = (os.path.join(carpetaAumentadas, nombre) for nombre in imagenes)
    if executor is None:
        yield from map(calcular, rutas)
        return

    # Acota la cantidad de tareas y resultados pendientes.
    for lote in batched(rutas, tamanoLote):
        yield from executor.map(calcular, lote)


def cargarOCrearFeatureBase(
    sufijo, calcularFeature, forma, dtype, imagenes, executor=None, tamanoLote=1
):
    archivo = f"featureBase{sufijo}.npy"
    try:
        return np.load(archivo)
    except FileNotFoundError:
        print(f"Creando {archivo}...")

    featureBase = np.empty((len(imagenes), *forma), dtype=dtype)
    tiempoInicio = time.monotonic()
    porcentajeAnterior = 0
    resultados = calcularFeatures(calcularFeature, imagenes, executor, tamanoLote)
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
    temporal = tempfile.NamedTemporaryFile(dir=".", suffix=".npy", delete=False)
    try:
        with temporal:
            np.save(temporal, featureBase)
        os.replace(temporal.name, archivo)
    finally:
        if os.path.exists(temporal.name):
            os.unlink(temporal.name)
    return featureBase


def cargarFeatures(procesos=None, *, distancias=None):
    distanciasPredeterminadas = (1, 10, 20, 40)
    distancias = distanciasPredeterminadas if distancias is None else tuple(distancias)
    if not distancias or any(
        not isinstance(d, (int, np.integer)) or d < 1 for d in distancias
    ):
        raise ValueError("distancias debe contener enteros positivos")

    sufijoDistancias = ""
    if distancias != distanciasPredeterminadas:
        sufijoDistancias = "_d" + "-".join(str(d) for d in distancias)

    descriptores = (
        (
            sufijoDistancias,
            partial(correlograma.calcularFeatureDeImagenCor, distancias=distancias),
            (len(distancias), n_col, n_col),
            np.float32,
        ),
        (
            "Autocorrelograma" + sufijoDistancias,
            partial(autocorrelograma.calcularFeatureDeImagenAutoCor, distancias=distancias),
            (len(distancias), n_col),
            np.float32,
        ),
        ("Histograma", histograma.calcularFeatureDeImagenHistograma, (n_col,), np.uint32),
    )

    imagenes = os.listdir(carpetaAumentadas)
    if procesos is None:
        procesos = min(4, os.cpu_count() or 1)
    if procesos < 1:
        raise ValueError("procesos debe ser al menos 1")

    if procesos == 1 or len(imagenes) < 2:
        return tuple(
            cargarOCrearFeatureBase(*descriptor, imagenes)
            for descriptor in descriptores
        )

    procesos = min(procesos, len(imagenes))
    with ProcessPoolExecutor(max_workers=procesos) as executor:
        return tuple(
            cargarOCrearFeatureBase(*descriptor, imagenes, executor, 4 * procesos)
            for descriptor in descriptores
        )


def main(procesos=None, *, distancias=None):
    if not os.path.exists(carpetaAumentadas):
        from aumentadorDeImagenes import crearMasImagenes

        print("Creando imagenes aumentadas...")
        crearMasImagenes()
    cargarFeatures(procesos=procesos, distancias=distancias)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Crea o carga las bases de caracteristicas."
    )
    parser.add_argument(
        "--procesos",
        type=int,
        metavar="N",
        help="cantidad de procesos para crear las bases (por defecto: hasta 4; 1: secuencial)",
    )
    args = parser.parse_args()
    if args.procesos is not None and args.procesos < 1:
        parser.error("--procesos debe ser al menos 1")
    main(procesos=args.procesos)
