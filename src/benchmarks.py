"""Mide consultas individuales contra las bases precalculadas del proyecto."""

import argparse
import json
import platform
import random
from itertools import cycle, islice
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .calcular_bases import DESCRIPTORES, abrir_base, ruta_base
from .comparador import calcular_distancias, operaciones_descriptor, ordenar_resultados
from .datasets import DATASETS, carpeta_dataset, inventario_dataset, normalizar_dataset
from .imagenes import leer_imagen
from .descriptores import DISTANCIAS_PREDETERMINADAS

OPERACIONES = ("lectura", "descriptor", "distancias", "ranking", "total")


def _ms(inicio, fin):
    return (fin - inicio) / 1_000_000


def medir_query(ruta, base, nombres, calcular, distancia, top_k):
    inicio = perf_counter_ns()
    imagen = leer_imagen(ruta)
    leida = perf_counter_ns()
    vector = calcular(imagen)
    extraido = perf_counter_ns()
    distancias = calcular_distancias(vector, base, distancia)
    comparado = perf_counter_ns()
    resultados = ordenar_resultados(distancias, nombres, top_k)
    fin = perf_counter_ns()
    tiempos = (
        _ms(inicio, leida),
        _ms(leida, extraido),
        _ms(extraido, comparado),
        _ms(comparado, fin),
        _ms(inicio, fin),
    )
    return {
        "imagen": str(ruta),
        "dimensiones": {"ancho": imagen.shape[1], "alto": imagen.shape[0]},
        "ms": dict(zip(OPERACIONES, tiempos, strict=True)),
        "top": [{"imagen": nombre, "distancia": valor} for nombre, valor in resultados],
    }


def _medir_base(base, archivo, nombres, tareas, descriptor, calentamiento, top_k):
    calcular, distancia = operaciones_descriptor(descriptor)
    primera = None
    for ruta, _ in islice(cycle(tareas), calentamiento):
        medicion = medir_query(ruta, base, nombres, calcular, distancia, top_k)
        if primera is None:
            primera = medicion["ms"]

    consultas = []
    for ruta, esperada in tareas:
        medicion = medir_query(ruta, base, nombres, calcular, distancia, top_k)
        medicion["esperada"] = esperada
        medicion["puesto_en_top_k"] = next(
            (
                i
                for i, item in enumerate(medicion["top"], 1)
                if item["imagen"] == esperada
            ),
            None,
        )
        consultas.append(medicion)

    latencias = {}
    for operacion in OPERACIONES:
        valores = [consulta["ms"][operacion] for consulta in consultas]
        latencias[operacion] = {
            "p50": float(np.median(valores)),
            "p95": float(np.percentile(valores, 95)),
        }

    conocidas = [consulta for consulta in consultas if consulta["esperada"] is not None]
    return {
        "descriptor": descriptor,
        "base": str(archivo),
        "filas": len(base),
        "bytes_descriptores": base.nbytes,
        "primera_query_calentamiento_ms": primera,
        "latencias_ms": latencias,
        "aciertos_mismo_archivo": {
            "evaluadas": len(conocidas),
            "top_1": sum(consulta["puesto_en_top_k"] == 1 for consulta in conocidas),
            "top_k": sum(
                consulta["puesto_en_top_k"] is not None for consulta in conocidas
            ),
        },
        "consultas": consultas,
    }


def ejecutar_benchmark(
    datasets=tuple(DATASETS),
    descriptores=DESCRIPTORES,
    *,
    imagenes=(),
    muestras=5,
    semilla=0,
    calentamiento=1,
    top_k=10,
    avisar=print,
):
    """Ejecuta una imagen por consulta, con bases mapeadas igual que en el notebook."""
    if muestras < 1 or top_k < 1 or calentamiento < 0:
        raise ValueError(
            "muestras y top_k deben ser positivos y calentamiento no puede ser negativo."
        )
    externas = tuple(Path(imagen).resolve(strict=True) for imagen in imagenes)
    if any(not ruta.is_file() for ruta in externas):
        raise ValueError("Cada consulta debe apuntar a un archivo.")
    reporte = {
        "entorno": {
            "sistema": platform.platform(),
            "procesador": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
        "configuracion": {
            "muestras_por_dataset": muestras,
            "semilla": semilla,
            "calentamiento_por_base": calentamiento,
            "top_k": top_k,
            "distancias": DISTANCIAS_PREDETERMINADAS,
            "bases": "memmap de solo lectura",
        },
        "resultados": [],
        "omitidos": [],
    }
    for dataset in datasets:
        dataset = normalizar_dataset(dataset)
        try:
            carpeta = carpeta_dataset(dataset)
            rutas, registros, fecha = inventario_dataset(carpeta)
            if not rutas:
                raise ValueError(f"El catálogo está vacío en {carpeta}.")
        except (OSError, ValueError) as error:
            reporte["omitidos"].append({"dataset": dataset, "motivo": str(error)})
            continue
        nombres = [ruta.name for ruta in rutas]
        if externas:
            directorio = carpeta.resolve()
            catalogo = set(nombres)
            tareas = [
                (
                    ruta,
                    (
                        ruta.name
                        if ruta.parent == directorio and ruta.name in catalogo
                        else None
                    ),
                )
                for ruta in externas
            ]
        else:
            ordenadas = sorted(rutas)
            muestra = random.Random(semilla).sample(
                ordenadas, min(muestras, len(rutas))
            )
            tareas = [(ruta, ruta.name) for ruta in muestra]

        for descriptor in descriptores:
            archivo = ruta_base(dataset, descriptor)
            inicio = perf_counter_ns()
            try:
                base = abrir_base(archivo, len(rutas), fecha, registros=registros)
            except (OSError, ValueError) as error:
                reporte["omitidos"].append(
                    {
                        "dataset": dataset,
                        "descriptor": descriptor,
                        "motivo": str(error),
                    }
                )
                continue
            apertura_ms = _ms(inicio, perf_counter_ns())
            avisar(
                f"{dataset} / {descriptor} · Consultas {len(tareas)} sobre {len(rutas):,} imágenes"
            )
            resultado = _medir_base(
                base, archivo, nombres, tareas, descriptor, calentamiento, top_k
            )
            del base
            resultado.update(dataset=dataset, apertura_base_ms=apertura_ms)
            reporte["resultados"].append(resultado)

    if any(resultado["descriptor"] == "dinov2" for resultado in reporte["resultados"]):
        import torch

        reporte["entorno"].update(
            torch=torch.__version__,
            dispositivo_dinov2=(
                torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
            ),
            hip=torch.version.hip,
        )
    return reporte


def mostrar_reporte(reporte, consola, *, mostrar_primero=False):
    tabla = Table(
        title="Latencia por consulta individual (ms)",
        box=box.SIMPLE_HEAD,
        padding=(0, 1, 0, 0),
        pad_edge=False,
    )
    columnas = (
        "Dataset",
        "Descriptor",
        "N",
        "Leer",
        "Vector",
        "Dist.",
        "Orden",
        "Total",
        "P95",
        "Top-k¹",
    )
    for titulo in columnas:
        if titulo == "Descriptor":
            tabla.add_column(
                titulo, min_width=max(map(len, DESCRIPTORES)), overflow="fold"
            )
        else:
            tabla.add_column(titulo, justify="left" if titulo == "Dataset" else "right")
    for resultado in reporte["resultados"]:
        latencias = resultado["latencias_ms"]
        aciertos = resultado["aciertos_mismo_archivo"]
        top_k = (
            f'{aciertos["top_k"]}/{aciertos["evaluadas"]}'
            if aciertos["evaluadas"]
            else "—"
        )
        tabla.add_row(
            resultado["dataset"],
            resultado["descriptor"],
            str(len(resultado["consultas"])),
            *(f"{latencias[operacion]['p50']:.2f}" for operacion in OPERACIONES),
            f"{latencias['total']['p95']:.2f}",
            top_k,
        )
    if reporte["resultados"]:
        consola.print(tabla)
        consola.print(
            "Medianas por operación y p95 del total. ¹ Reencuentro del mismo archivo."
        )
    dispositivo = reporte["entorno"].get("dispositivo_dinov2")
    if dispositivo:
        consola.print(Text(f"DINOv2 · {dispositivo}"))
    for omitido in reporte["omitidos"]:
        descriptor = omitido.get("descriptor")
        origen = (
            f'{omitido["dataset"]} / {descriptor}' if descriptor else omitido["dataset"]
        )
        consola.print(Text(f'Omitido {origen} · {omitido["motivo"]}', style="yellow"))
    if mostrar_primero:
        for resultado in reporte["resultados"]:
            for consulta in resultado["consultas"]:
                primero = consulta["top"][0]
                consola.print(
                    Text(
                        f'{resultado["dataset"]} / {resultado["descriptor"]} · '
                        f'{Path(consulta["imagen"]).name} → {primero["imagen"]} '
                        f'({primero["distancia"]:.6g})'
                    )
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", action="append", choices=DATASETS, type=normalizar_dataset
    )
    parser.add_argument("--descriptor", action="append", choices=DESCRIPTORES)
    parser.add_argument(
        "--query",
        action="append",
        type=Path,
        help="imagen de consulta; se puede repetir",
    )
    parser.add_argument(
        "--muestras", type=int, default=5, help="consultas del catálogo por dataset"
    )
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument(
        "--calentamiento", type=int, default=1, help="consultas descartadas por base"
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--json", type=Path, help="guardar mediciones y rankings por consulta"
    )
    args = parser.parse_args()
    consola = Console()
    try:
        reporte = ejecutar_benchmark(
            args.dataset or tuple(DATASETS),
            args.descriptor or DESCRIPTORES,
            imagenes=args.query or (),
            muestras=args.muestras,
            semilla=args.semilla,
            calentamiento=args.calentamiento,
            top_k=args.top_k,
            avisar=consola.print,
        )
        if args.json is not None:
            args.json.write_text(
                json.dumps(reporte, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    mostrar_reporte(reporte, consola, mostrar_primero=bool(args.query))
    return 0 if reporte["resultados"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
