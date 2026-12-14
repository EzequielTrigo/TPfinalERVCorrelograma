import io
import os
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import call, patch

import cv2
import numpy as np

from .benchmarks import OPERACIONES, ejecutar_benchmark
from .calcular_bases import (
    abrir_base,
    cargar_bases,
    main as cli_calcular_bases,
    ruta_base,
)
from .comparador import comparador, query
from .datasets import (
    DATASETS,
    DATASET_PREDETERMINADO,
    archivos_dataset,
    carpeta_dataset,
    inventario_dataset,
)
from .descriptores import (
    DIMENSION_DINOV2,
    DISTANCIAS_PREDETERMINADAS,
    calcular_autocorrelograma,
    calcular_correlograma,
    calcular_histograma,
)
from .imagenes import leer_imagen


class PruebasDeBusqueda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        distancias = DISTANCIAS_PREDETERMINADAS
        cls.extractores = (
            partial(calcular_correlograma, distancias=distancias),
            partial(calcular_autocorrelograma, distancias=distancias),
            calcular_histograma,
        )
        colores = {
            "rojo.png": (32, 32, 192),
            "verde.png": (32, 192, 32),
            "azul.png": (192, 32, 32),
        }

        with tempfile.TemporaryDirectory() as temporal, chdir(temporal):
            carpeta = DATASETS[DATASET_PREDETERMINADO]
            carpeta.mkdir(parents=True)
            for nombre, color in colores.items():
                imagen = np.empty((48, 48, 3), dtype=np.uint8)
                imagen[:] = color
                if not cv2.imwrite(str(carpeta / nombre), imagen):
                    raise OSError(f"No se pudo guardar la imagen de prueba {nombre}")

            cls.nombres = os.listdir(carpeta)
            cls.consulta = cv2.imread(str(carpeta / "rojo.png"))
            cls.vectores_dinov2 = np.ones(
                (len(colores), DIMENSION_DINOV2), dtype=np.float32
            )
            salida = io.StringIO()
            with (
                redirect_stdout(salida),
                patch(
                    "src.calcular_bases.calcular_dinov2_lote",
                    return_value=cls.vectores_dinov2,
                ) as dinov2,
            ):
                cargar_bases(procesos=1, distancias=distancias)
                cls.bases = cargar_bases(procesos=1, distancias=distancias)
            cls.llamadas_dinov2 = dinov2.call_count
            cls.salida = salida.getvalue()

    def test_dinov2_se_calcula_por_defecto_y_se_reutiliza(self):
        self.assertEqual(len(self.bases), 4)
        self.assertEqual(self.llamadas_dinov2, 1)
        np.testing.assert_array_equal(self.bases[3], self.vectores_dinov2)
        self.assertIn("DINOv2 · Guardando | 100.0% | 3/3 imágenes", self.salida)
        self.assertIn("DINOv2 · En caché | 100.0% | 3/3 imágenes", self.salida)
        self.assertIn("Restante 00:00:00", self.salida)

    def test_consulta_exacta_en_las_tres_bases(self):
        for calcular, base in zip(self.extractores, self.bases):
            with self.subTest(forma=base.shape):
                resultados = comparador(calcular(self.consulta), base, self.nombres)
                self.assertEqual(len(resultados), 3)
                self.assertEqual(resultados[0], ("rojo.png", 0.0))
                self.assertTrue(all(distancia > 0 for _, distancia in resultados[1:]))

    def test_consulta_parecida_recupera_la_imagen_original(self):
        consulta = self.consulta.copy()
        consulta[:4, :4] = (32, 192, 32)

        for calcular, base in zip(self.extractores, self.bases):
            with self.subTest(forma=base.shape):
                resultados = comparador(calcular(consulta), base, self.nombres)
                nombre, distancia = resultados[0]
                self.assertEqual(nombre, "rojo.png")
                self.assertGreater(distancia, 0)
                self.assertLess(distancia, resultados[1][1])


    def test_correlogramas_conservan_los_votos_en_su_intervalo_de_color(self):
        for calcular in self.extractores[:2]:
            with self.subTest(descriptor=calcular.func.__name__):
                feature = calcular(self.consulta)
                filas = feature.reshape(len(feature), -1)
                np.testing.assert_array_equal(np.count_nonzero(filas, axis=1), 1)

    def test_correlogramas_recuperan_la_misma_prenda_en_otra_toma(self):
        archivo = Path(__file__).resolve().parents[1] / "archive"
        fotos = archivo / "imagenes_nuestras_para_query"
        consulta = leer_imagen(fotos / "fotoeze2fondoSimilar.jpg")
        referencia = leer_imagen(fotos / "imagenes_en_DB/fotoeze2v0.jpg")
        casos = (
            ("correlograma", self.extractores[0], "d9cf9703-1375-4381-a625-d4ea016cc47c.jpg"),
            ("autocorrelograma", self.extractores[1], "41ead3d3-9d88-435e-8e6d-2c283fac7e91.jpg"),
        )
        for descriptor, calcular, nombre in casos:
            with self.subTest(descriptor=descriptor):
                otra_prenda = leer_imagen(archivo / "images_compressed" / nombre)
                base = np.stack([calcular(otra_prenda), calcular(referencia)])
                [(indice, distancia)] = query(consulta, base, descriptor, top_k=1)
                self.assertEqual(indice, 1)
                self.assertGreater(distancia, 0)


class PruebasDeRanking(unittest.TestCase):
    def test_top_diez_combina_resultados_de_ambos_bloques(self):
        valores = np.concatenate((np.arange(7, 19), np.arange(7)))
        base = valores.astype(np.uint32).reshape(-1, 1)
        nombres = [f"{valor}.png" for valor in valores]

        resultados = comparador(np.zeros(1), base, nombres)

        self.assertEqual(
            [nombre for nombre, _ in resultados], [f"{i}.png" for i in range(10)]
        )
        esperadas = np.arange(10) / (1 + np.arange(10))
        np.testing.assert_allclose(
            [distancia for _, distancia in resultados], esperadas
        )

    def test_base_vacia_devuelve_cero_resultados(self):
        resultados = comparador(np.zeros(64), np.empty((0, 64), dtype=np.uint32), [])
        self.assertEqual(resultados, [])


class PruebasDeDatasets(unittest.TestCase):
    def test_correlogramas_separan_bases_por_version_y_distancias(self):
        distancias_anteriores = (1, 10, 20, 40)
        with (
            tempfile.TemporaryDirectory() as temporal,
            chdir(temporal),
            redirect_stdout(io.StringIO()),
        ):
            carpeta = DATASETS["paletas"]
            carpeta.mkdir(parents=True)
            imagen = np.full((48, 48, 3), 128, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(carpeta / "prenda.png"), imagen))

            prefijos = {
                "correlograma": "featureBase",
                "autocorrelograma": "featureBaseAutocorrelograma",
            }
            for descriptor, prefijo in prefijos.items():
                with self.subTest(descriptor=descriptor):
                    (anterior,) = cargar_bases(
                        procesos=1,
                        descriptor=descriptor,
                        distancias=distancias_anteriores,
                    )
                    ruta_anterior = ruta_base(
                        "paletas", descriptor, distancias=distancias_anteriores
                    )
                    ruta_actual = ruta_base("paletas", descriptor)
                    rutas_legacy = (
                        ruta_actual.with_name(f"{prefijo}_d1-4-6-8.npy"),
                        ruta_actual.with_name(f"{prefijo}_lab_v2_d1-4-6-8.npy"),
                    )
                    base_legacy = np.zeros_like(anterior)
                    for ruta in rutas_legacy:
                        np.save(ruta, base_legacy)
                    (actual,) = cargar_bases(procesos=1, descriptor=descriptor)

                    self.assertNotEqual(ruta_actual, ruta_anterior)
                    self.assertNotIn(ruta_actual, rutas_legacy)
                    self.assertEqual(actual.shape, anterior.shape)
                    self.assertFalse(np.array_equal(actual, anterior))
                    self.assertFalse(np.array_equal(actual, base_legacy))
                    np.testing.assert_array_equal(np.load(ruta_anterior), anterior)
                    for ruta in rutas_legacy:
                        np.testing.assert_array_equal(np.load(ruta), base_legacy)
                    self.assertEqual(
                        query(imagen, actual, descriptor, top_k=1), [(0, 0.0)]
                    )

    def test_cli_calcula_todos_los_datasets_o_solo_el_elegido(self):
        with (
            patch("src.calcular_bases.carpeta_dataset", return_value=Path(".")),
            patch("src.calcular_bases.cargar_bases") as cargar,
        ):
            cli_calcular_bases([])
            self.assertEqual(
                cargar.call_args_list,
                [
                    call(
                        procesos=None, distancias=None, dataset=dataset, descriptor=None
                    )
                    for dataset in ("hue", "paletas", "fashion")
                ],
            )

            cargar.reset_mock()
            cli_calcular_bases(["--dataset", "Fashion", "--descriptor", "histograma"])
            cargar.assert_called_once_with(
                procesos=None,
                distancias=None,
                dataset="fashion",
                descriptor="histograma",
            )

    def test_fashion_se_indexa_y_consulta_por_separado(self):
        with tempfile.TemporaryDirectory() as temporal, chdir(temporal):
            carpeta = Path("Datasets/Fashion/myntradataset/images")
            carpeta.mkdir(parents=True)
            for nombre, color in (("b.jpg", (0, 0, 255)), ("a.jpg", (0, 255, 0))):
                imagen = np.full((48, 48, 3), color, dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(carpeta / nombre), imagen))
            (carpeta / "metadata.csv").touch()

            with redirect_stdout(io.StringIO()):
                cargar_bases(procesos=1, dataset="Fashion", descriptor="histograma")
            rutas, fecha = archivos_dataset(carpeta_dataset("fashion"))
            matriz = abrir_base(ruta_base("fashion", "histograma"), len(rutas), fecha)
            imagen = cv2.imread(str(carpeta / "b.jpg"))
            nombres = [ruta.name for ruta in rutas]
            resultados = query(imagen, matriz, "histograma", dbNames=nombres)
            del matriz
            self.assertEqual(resultados[0], ("b.jpg", 0.0))

            reporte = ejecutar_benchmark(
                datasets=("fashion",),
                descriptores=("histograma", "correlograma"),
                imagenes=(carpeta / "b.jpg",),
                calentamiento=0,
                top_k=1,
                avisar=lambda _: None,
            )
            (resultado,) = reporte["resultados"]
            (consulta,) = resultado["consultas"]
            self.assertEqual(consulta["top"], [{"imagen": "b.jpg", "distancia": 0.0}])
            self.assertEqual(consulta["puesto_en_top_k"], 1)
            self.assertEqual(tuple(consulta["ms"]), OPERACIONES)
            self.assertAlmostEqual(
                consulta["ms"]["total"],
                sum(consulta["ms"][op] for op in OPERACIONES[:-1]),
            )
            self.assertEqual(reporte["omitidos"][0]["descriptor"], "correlograma")

    def test_migracion_reutiliza_la_base_de_paletas(self):
        with tempfile.TemporaryDirectory() as temporal, chdir(temporal):
            legado = Path("imagenesAumentadasLuminosidad")
            legado.mkdir()
            (legado / "prenda.jpg").touch()
            cache = Path("bin/featurebases/luminosidad")
            cache.mkdir(parents=True)
            matriz = np.ones((1, 64), dtype=np.uint32)
            np.save(cache / "featureBaseHistograma.npy", matriz)

            with redirect_stdout(io.StringIO()):
                for _ in range(2):
                    (base,) = cargar_bases(
                        procesos=1,
                        transformacion="luminosidad",
                        descriptor="histograma",
                    )
                    np.testing.assert_array_equal(base, matriz)
            self.assertTrue((DATASETS["paletas"] / "prenda.jpg").is_file())
            self.assertFalse(legado.exists())
            self.assertFalse(cache.exists())
            self.assertTrue(
                ruta_base("paletas", "histograma").with_suffix(".json").is_file()
            )

    def test_indexa_heic_y_lo_recupera_sin_generar_un_jpg(self):
        from PIL import Image
        from pillow_heif import from_pillow

        with (
            tempfile.TemporaryDirectory() as temporal,
            chdir(temporal),
            redirect_stdout(io.StringIO()),
        ):
            carpeta = DATASETS["paletas"]
            carpeta.mkdir(parents=True)
            jpg = carpeta / "verde.jpg"
            self.assertTrue(
                cv2.imwrite(str(jpg), np.full((32, 48, 3), (20, 220, 20), np.uint8))
            )
            opciones = dict(procesos=1, dataset="paletas", descriptor="histograma")
            cargar_bases(**opciones)

            heic = carpeta / "roja.HEIC"
            from_pillow(Image.new("RGB", (48, 32), (220, 30, 10))).save(heic)
            original = heic.read_bytes()
            imagen = leer_imagen(heic)
            self.assertEqual(imagen.shape, (32, 48, 3))
            self.assertEqual(imagen.dtype, np.uint8)
            self.assertGreater(imagen[16, 24, 2], 200)

            with patch("src.calcular_bases._leer_imagen", wraps=leer_imagen) as leer:
                (base,) = cargar_bases(**opciones)
                leer.assert_called_once_with(heic)
            rutas, _ = archivos_dataset(carpeta)
            resultados = query(
                imagen, base, "histograma", dbNames=[ruta.name for ruta in rutas]
            )
            self.assertEqual(resultados[0], ("roja.HEIC", 0.0))
            self.assertEqual(set(carpeta.iterdir()), {jpg, heic})
            self.assertEqual(heic.read_bytes(), original)

    def test_incremental_solo_calcula_las_imagenes_nuevas_o_modificadas(self):
        with (
            tempfile.TemporaryDirectory() as temporal,
            chdir(temporal),
            redirect_stdout(io.StringIO()),
        ):
            carpeta = DATASETS["paletas"]
            carpeta.mkdir(parents=True)
            opciones = dict(procesos=1, dataset="paletas", descriptor="histograma")

            def guardar(nombre, color):
                ruta = carpeta / nombre
                self.assertTrue(
                    cv2.imwrite(str(ruta), np.full((24, 24, 3), color, np.uint8))
                )
                return ruta

            intacta = guardar("m.png", (32, 32, 192))
            modificada = guardar("x.png", (32, 192, 32))
            borrada = guardar("z.png", (192, 32, 32))
            cargar_bases(**opciones)
            archivo = ruta_base("paletas", "histograma")

            borrada.unlink()
            fecha_anterior = modificada.stat().st_mtime_ns
            guardar(modificada.name, (192, 192, 32))
            fecha_nueva = fecha_anterior + 1_000_000_000
            os.utime(modificada, ns=(fecha_nueva, fecha_nueva))
            nueva = guardar("a.png", (192, 32, 192))
            rutas, registros, ultima = inventario_dataset(carpeta)
            with self.assertRaisesRegex(ValueError, "desactualizada"):
                abrir_base(archivo, len(rutas), ultima, registros=registros)

            imagenes_leidas = []

            def leer(ruta):
                imagenes_leidas.append(ruta)
                return cv2.imread(str(ruta))

            with patch("src.calcular_bases._leer_imagen", side_effect=leer):
                (base,) = cargar_bases(**opciones)
                self.assertCountEqual(imagenes_leidas, [modificada, nueva])
                (cache,) = cargar_bases(**opciones)
                self.assertEqual(len(imagenes_leidas), 2)
            self.assertIn(intacta, rutas)
            np.testing.assert_array_equal(base, cache)
            for fila, ruta in zip(base, rutas, strict=True):
                np.testing.assert_array_equal(
                    fila, calcular_histograma(cv2.imread(str(ruta)))
                )

    def test_publicacion_interrumpida_conserva_las_filas_previas(self):
        with (
            tempfile.TemporaryDirectory() as temporal,
            chdir(temporal),
            redirect_stdout(io.StringIO()),
        ):
            carpeta = DATASETS["paletas"]
            carpeta.mkdir(parents=True)
            opciones = dict(procesos=1, dataset="paletas", descriptor="histograma")
            imagen = np.full((24, 24, 3), 100, np.uint8)
            self.assertTrue(cv2.imwrite(str(carpeta / "primera.jpg"), imagen))
            (original,) = cargar_bases(**opciones)
            archivo = ruta_base("paletas", "histograma")
            rutas, registros, ultima = inventario_dataset(carpeta)
            nueva = carpeta / "segunda.jpg"
            self.assertTrue(cv2.imwrite(str(nueva), imagen))

            reemplazar = os.replace

            def interrumpir(origen, destino):
                if destino == archivo:
                    raise PermissionError("base en uso")
                reemplazar(origen, destino)

            with patch("src.calcular_bases.os.replace", side_effect=interrumpir):
                with self.assertRaisesRegex(PermissionError, "base en uso"):
                    cargar_bases(**opciones)
            base = abrir_base(
                archivo, len(rutas), ultima, registros=registros, mmap_mode=None
            )
            np.testing.assert_array_equal(base, original)

            with patch("src.calcular_bases._leer_imagen", return_value=imagen) as leer:
                (actualizada,) = cargar_bases(**opciones)
                self.assertEqual(len(actualizada), 2)
                leer.assert_called_once_with(nueva)


if __name__ == "__main__":
    unittest.main()
