import os
import tempfile
import time

import cv2
import numpy as np

import autocorrelograma
import correlograma
import histograma
from aumentadorDeImagenes import crearMasImagenes

carpetaAumentadas = "./imagenesAumentadas/"
descriptores = (
    (
        "",
        correlograma.calcularFeatureDeImagenCor,
        (len(correlograma.distancias), correlograma.n_col, correlograma.n_col),
        np.float32,
    ),
    (
        "Autocorrelograma",
        autocorrelograma.calcularFeatureDeImagenAutoCor,
        (len(autocorrelograma.distancias), autocorrelograma.n_col),
        np.float32,
    ),
    (
        "Histograma",
        histograma.calcularFeatureDeImagenHistograma,
        (histograma.n_col,),
        np.uint32,
    ),
)


def cargarOCrearFeatureBase(sufijo, calcularFeature, forma, dtype, imagenes):
    archivo = f"featureBase{sufijo}.npy"
    try:
        return np.load(archivo)
    except FileNotFoundError:
        print(f"Creando {archivo}...")

    featureBase = np.empty((len(imagenes), *forma), dtype=dtype)
    tiempoInicio = time.monotonic()
    porcentajeAnterior = 0
    for numero, nombre in enumerate(imagenes, 1):
        ruta = os.path.join(carpetaAumentadas, nombre)
        imagen = cv2.imread(ruta)
        if imagen is None:
            raise ValueError(f"No se pudo leer la imagen: {ruta}")
        featureBase[numero - 1] = calcularFeature(imagen)

        avance = numero / len(imagenes)
        porcentaje = int(avance * 100)
        if porcentaje > porcentajeAnterior:
            minutosRestantes = (time.monotonic() - tiempoInicio) * (1 / avance - 1) / 60
            print(
                f"{porcentaje}%, cantImagenesAgregadas: {numero}, "
                f"tiempo estimado restante: {minutosRestantes:.2f} minutos"
            )
            porcentajeAnterior = porcentaje

    temporal = tempfile.NamedTemporaryFile(dir=".", suffix=".npy", delete=False)
    try:
        with temporal:
            np.save(temporal, featureBase)
        os.replace(temporal.name, archivo)
    finally:
        if os.path.exists(temporal.name):
            os.unlink(temporal.name)
    return featureBase


def cargarFeatures():
    imagenes = os.listdir(carpetaAumentadas)
    return tuple(
        cargarOCrearFeatureBase(sufijo, calcularFeature, forma, dtype, imagenes)
        for sufijo, calcularFeature, forma, dtype in descriptores
    )


def main():
    if not os.path.exists(carpetaAumentadas):
        print("Creando imagenes aumentadas...")
        crearMasImagenes()
    cargarFeatures()


if __name__ == "__main__":
    main()
