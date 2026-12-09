Provisorio 
(python 3.14.4)
En una terminal crear un venv de python (python3 -m venv venv) y activarlo (source venv/bin/activate). Luego instalar las dependencias necesarias con python -m pip install -r requirements.txt.

Desde la raíz del proyecto, ejecutá los módulos con el entorno virtual activo.

```sh
python -m src.calcular_bases
python -m src.aumentador_de_imagenes --transformacion hue
python -m unittest discover -v
python -m src.benchmarks
```

## Datasets

| Opción de `--dataset` | Carpeta |
| --- | --- |
| `paletas` | `Datasets/PrendasPaletas` |
| `hue` | `Datasets/PrendasHue` |
| `fashion` | `Datasets/Fashion/images` |

Para usar Fashion, descargá [Fashion Product Images (Small)](https://www.kaggle.com/paramaggarwal/fashion-product-images-small/notebooks) y extraelo en `Datasets/Fashion`. También se admite `Datasets/Fashion/myntradataset/images`. Se indexan las fotos tal como vienen en la carpeta. Las bases se guardan en `bin/featurebases/fashion`.

```sh
python -m src.calcular_bases --dataset fashion --descriptor histograma
```

Sin argumentos, `python -m src.calcular_bases` calcula o reutiliza los cuatro descriptores para Hue, Paletas y Fashion. Usá `--dataset` para elegir un solo catálogo o `--descriptor` para elegir un solo descriptor. Las bases vigentes se reutilizan.

Cada base guarda un manifiesto `.json` junto al `.npy`. Al volver a ejecutar el comando después de agregar o modificar imágenes, se calculan solo sus descriptores. Las filas vigentes se copian al nuevo archivo y las imágenes eliminadas se excluyen. Una base antigua que todavía esté vigente se registra al ejecutar el comando sin recalcularla. Si el catálogo ya cambió antes de que existiera el manifiesto, esa base requiere un recálculo inicial.

En `src/consulta_imagenes.ipynb`, elegí `dataset = "fashion"`, `"hue"` o `"paletas"` y volvé a ejecutar la celda de configuración. La búsqueda y la evaluación por lotes usan las bases calculadas para ese catálogo.

## Benchmark de consultas individuales

```sh
python -m src.benchmarks --dataset fashion --descriptor dinov2 --query foto.jpg --json benchmark.json
```

`--dataset`, `--descriptor` y `--query` se pueden repetir. `--muestras`, `--semilla`, `--calentamiento` y `--top-k` ajustan el experimento. Las bases se abren en el mismo modo que el notebook y, si faltan o están desactualizadas, se muestran como omitidas. El top-k de aciertos indica cuántas imágenes del catálogo se recuperaron a sí mismas. Para comparar las latencias con una foto externa idéntica en todos los datasets, usá `--query`.
