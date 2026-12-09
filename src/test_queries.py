import io
import os
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from .comparador import comparador, query
from .datasets import DATASETS, DATASET_PREDETERMINADO, archivos_dataset, carpeta_dataset
from .descriptores import (
    DIMENSION_DINOV2,
    calcular_autocorrelograma,
    calcular_correlograma,
    calcular_histograma,
)
from .main import abrir_base, cargar_bases, ruta_base


class PruebasDeBusqueda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        distancias = (1, 10, 20, 40)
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
            cls.vectores_dinov2 = np.ones((len(colores), DIMENSION_DINOV2), dtype=np.float32)
            salida = io.StringIO()
            with (
                redirect_stdout(salida),
                patch("src.main.calcular_dinov2_lote", return_value=cls.vectores_dinov2) as dinov2,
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


class PruebasDeRanking(unittest.TestCase):
    def test_top_diez_combina_resultados_de_ambos_bloques(self):
        valores = np.concatenate((np.arange(7, 1007), np.arange(7)))
        base = valores.astype(np.uint32).reshape(-1, 1)
        nombres = [f"{valor}.png" for valor in valores]

        resultados = comparador(np.zeros(1), base, nombres)

        self.assertEqual([nombre for nombre, _ in resultados], [f"{i}.png" for i in range(10)])
        esperadas = np.arange(10) / (1 + np.arange(10))
        np.testing.assert_allclose([distancia for _, distancia in resultados], esperadas)

    def test_base_vacia_devuelve_cero_resultados(self):
        resultados = comparador(np.zeros(64), np.empty((0, 64), dtype=np.uint32), [])
        self.assertEqual(resultados, [])


class PruebasDeDatasets(unittest.TestCase):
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
                        procesos=1, transformacion="luminosidad", descriptor="histograma"
                    )
                    np.testing.assert_array_equal(base, matriz)
            self.assertTrue((DATASETS["paletas"] / "prenda.jpg").is_file())
            self.assertFalse(legado.exists())
            self.assertFalse(cache.exists())


if __name__ == "__main__":
    unittest.main()
