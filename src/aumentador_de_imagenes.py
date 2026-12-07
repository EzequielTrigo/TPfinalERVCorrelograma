import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
from skimage import color

carpeta = "./archive/images_compressed/"
TRANSFORMACION_PREDETERMINADA = "luminosidad"
CARPETAS_AUMENTADAS = {
    "hue": "./imagenesAumentadas/",
    "luminosidad": "./imagenesAumentadasLuminosidad/",
}

ESCALA_IMAGEN = 0.5
PALETAS_RGB = (
    ((25, 55, 110), (165, 210, 245)),  # Azul
    ((110, 24, 55), (245, 180, 200)),  # Bordó
)


def mascara_prenda(imagen):
    """Estima la prenda con GrabCut usando el borde exterior como fondo."""
    alto, ancho = imagen.shape[:2]
    if min(alto, ancho) < 3:
        return np.zeros((alto, ancho), dtype=bool)

    margen = max(1, round(min(alto, ancho) * 0.02))
    rectangulo = (margen, margen, ancho - 2 * margen, alto - 2 * margen)
    mascara = np.zeros((alto, ancho), dtype=np.uint8)
    # En imágenes diminutas GrabCut no tiene suficientes muestras de primer plano.
    if rectangulo[2] * rectangulo[3] < 5:
        return mascara.astype(bool)

    modeloFondo = np.zeros((1, 65), dtype=np.float64)
    modeloPrenda = np.zeros_like(modeloFondo)
    cv2.grabCut(
        imagen, mascara, rectangulo, modeloFondo, modeloPrenda, 3, cv2.GC_INIT_WITH_RECT
    )
    if not np.any(mascara == cv2.GC_PR_FGD):
        # Si el rectángulo no alcanza, se usa el centro como muestra de la prenda.
        mascara.fill(cv2.GC_BGD)
        mascara[margen:-margen, margen:-margen] = cv2.GC_PR_BGD
        centro = (ancho // 2, alto // 2)
        region = (round(ancho * 0.30), round(alto * 0.30))
        muestra = (round(ancho * 0.08), round(alto * 0.08))
        cv2.ellipse(mascara, centro, region, 0, 0, 360, cv2.GC_PR_FGD, -1)
        cv2.ellipse(mascara, centro, muestra, 0, 0, 360, cv2.GC_FGD, -1)
        cv2.grabCut(
            imagen, mascara, None, modeloFondo, modeloPrenda, 3, cv2.GC_INIT_WITH_MASK
        )
    return (mascara == cv2.GC_FGD) | (mascara == cv2.GC_PR_FGD)


def variantes_luminosidad(imagen):
    mascara = mascara_prenda(imagen)
    luminosidad = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    for oscuro, claro in PALETAS_RGB:
        mapaBGR = np.rint(np.linspace(oscuro[::-1], claro[::-1], 256))
        recoloreada = imagen.copy()
        recoloreada[mascara] = mapaBGR[luminosidad[mascara]].astype(np.uint8)
        yield recoloreada


def variantes_hue(imagen):
    mascara = mascara_prenda(imagen)
    imHSV = color.rgb2hsv(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
    for angulo in (120, 240):
        varianteHSV = imHSV.copy()
        varianteHSV[mascara, 0] = (imHSV[mascara, 0] + angulo / 360) % 1.0
        imRGB = (color.hsv2rgb(varianteHSV) * 255).clip(0, 255).astype(np.uint8)
        yield cv2.cvtColor(imRGB, cv2.COLOR_RGB2BGR)


def aumentar_imagen(ruta, destino, transformacion):
    im = cv2.imread(str(ruta))
    if im is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta}")
    alto, ancho = im.shape[:2]
    tamano = (
        max(1, round(ancho * ESCALA_IMAGEN)),
        max(1, round(alto * ESCALA_IMAGEN)),
    )

    # Mantiene el reescalado :p
    im = cv2.resize(
        im,
        None if transformacion == "hue" else tamano,
        fx=max(ESCALA_IMAGEN, 1 / ancho),
        fy=max(ESCALA_IMAGEN, 1 / alto),
        interpolation=cv2.INTER_AREA,
    )
    original = cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if transformacion == "hue" else im
    generarVariantes = variantes_hue if transformacion == "hue" else variantes_luminosidad
    # Hace que GrabCut sea reproducible con cualquier reparto entre procesos.
    cv2.setRNGSeed(0)
    for version, variante in enumerate((original, *generarVariantes(im))):
        salida = destino / f"{ruta.stem}v{version}.jpg"
        if not cv2.imwrite(str(salida), variante):
            raise OSError(f"No se pudo guardar la imagen: {salida}")


def _procesar_imagenes(aumentar, imagenes, procesos):
    if procesos <= 1:
        yield from map(aumentar, imagenes)
        return

    # Limita los hilos internos de OpenCV para evitar sobrecargar el CPU.
    with ProcessPoolExecutor(
        max_workers=procesos, initializer=cv2.setNumThreads, initargs=(1,)
    ) as executor:
        for lote in batched(imagenes, 4 * procesos):
            yield from executor.map(aumentar, lote)


def crear_imagenes_aumentadas(transformacion=TRANSFORMACION_PREDETERMINADA, *, procesos=None):
    if procesos is None:
        procesos = min(4, os.cpu_count() or 1)
    if procesos < 1:
        raise ValueError("procesos debe ser al menos 1")

    destino = Path(CARPETAS_AUMENTADAS[transformacion])
    imagenes = sorted(ruta for ruta in Path(carpeta).iterdir() if ruta.is_file())
    destino.mkdir(exist_ok=True)
    procesos = min(procesos, len(imagenes))
    # Mantiene el orden de escritura si dos entradas comparten nombre de salida.
    if len({ruta.stem.casefold() for ruta in imagenes}) < len(imagenes):
        procesos = 1

    aumentar = partial(aumentar_imagen, destino=destino, transformacion=transformacion)
    porcentaje = 0
    for i, _ in enumerate(_procesar_imagenes(aumentar, imagenes, procesos), 1):
        valorPorcentaje = i * 100 // len(imagenes)
        if valorPorcentaje > porcentaje:
            print(f"{valorPorcentaje}%, cantImagenesAgregadas: {i * 3}", flush=True)
            porcentaje = valorPorcentaje


def eliminar_imagenes_vacias():
    for imagen in os.listdir(carpeta):
        im = cv2.imread(carpeta + imagen)
        if im is None:
            print("Elimino: " + imagen)
            os.remove(carpeta + imagen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Genera variantes de color de las imágenes.",
        epilog="Salidas: hue en imagenesAumentadas/, luminosidad en imagenesAumentadasLuminosidad/.",
    )
    parser.add_argument(
        "--transformacion",
        choices=CARPETAS_AUMENTADAS,
        default=TRANSFORMACION_PREDETERMINADA,
        help="hue rota el tono, luminosidad aplica paletas azul y bordó (por defecto: %(default)s)",
    )
    parser.add_argument(
        "--procesos",
        type=int,
        metavar="N",
        help="cantidad de procesos para aumentar las imágenes (por defecto: hasta 4; 1: secuencial)",
    )
    args = parser.parse_args()
    if args.procesos is not None and args.procesos < 1:
        parser.error("--procesos debe ser al menos 1")
    crear_imagenes_aumentadas(args.transformacion, procesos=args.procesos)
