import io
import os
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from autocorrelograma import calcularFeatureDeImagenAutoCor
from aumentadorDeImagenes import destinos, transformacionPredeterminada
from comparador import comparador
from correlograma import calcularFeatureDeImagenCor
from histograma import calcularFeatureDeImagenHistograma
from main import cargarFeatures


class PruebasDeBusqueda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        distancias = (1, 10, 20, 40)
        cls.extractores = (
            partial(calcularFeatureDeImagenCor, distancias=distancias),
            partial(calcularFeatureDeImagenAutoCor, distancias=distancias),
            calcularFeatureDeImagenHistograma,
        )
        colores = {
            "rojo.png": (32, 32, 192),
            "verde.png": (32, 192, 32),
            "azul.png": (192, 32, 32),
        }

        with tempfile.TemporaryDirectory() as temporal, chdir(temporal):
            carpeta = Path(destinos[transformacionPredeterminada])
            carpeta.mkdir()
            for nombre, color in colores.items():
                imagen = np.empty((48, 48, 3), dtype=np.uint8)
                imagen[:] = color
                if not cv2.imwrite(str(carpeta / nombre), imagen):
                    raise OSError(f"No se pudo guardar la imagen de prueba {nombre}")

            cls.nombres = os.listdir(carpeta)
            cls.consulta = cv2.imread(str(carpeta / "rojo.png"))
            with redirect_stdout(io.StringIO()):
                cargarFeatures(procesos=1, distancias=distancias)
                cls.bases = cargarFeatures(procesos=1, distancias=distancias)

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


if __name__ == "__main__":
    unittest.main()
