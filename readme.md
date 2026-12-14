# Búsqueda de prendas por similitud

El proyecto compara cuatro descriptores para recuperar prendas similares a partir de una foto. Incluye un notebook para explorar los rankings, una app de cámara y un benchmark de latencia.

## Configuración

Usá Python 3.13, la versión con la que se probó el proyecto (no garantizamos nada si se prueba en otra eh). Desde la raíz del repo, creá y activá un entorno virtual.

En Windows, con PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

En Linux o macOS (+1 punto)

```sh
python3 -m venv .venv
source .venv/bin/activate
```

Instalá las dependencias en el entorno virtual.

```sh
python -m pip install -r requirements.txt
```

## Primera consulta

1. Generá el catálogo Paletas y calculá su base de histogramas. Si el catálogo todavía no existe, el comando lo genera a partir de las fotos en `archive/images_compressed`.

   ```sh
   python -m src.calcular_bases --dataset paletas --descriptor histograma
   ```

2. Abrí [el notebook](src/consulta_imagenes.ipynb) en Jupyter o VS Code, seleccioná el kernel de `.venv` y ejecutá las celdas de arriba hacia abajo.
3. Elegí **Paletas** y ajustá **Top K**. Hacé clic en **Elegir imagen** y seleccioná una foto, por ejemplo [Queries/fotoEze1.jpg](Queries/fotoEze1.jpg). En el segundo diálogo podés elegir una respuesta esperada del catálogo para ver su puesto o cancelar para ver solo los resultados.

## Datasets y bases

| `--dataset` | Carpeta | Origen |
| --- | --- | --- |
| `paletas` | `Datasets/PrendasPaletas` | Fotos originales y variantes con paletas azul y bordó |
| `hue` | `Datasets/PrendasHue` | Fotos originales y variantes con rotación del tono |
| `fashion` | `Datasets/Fashion/images` | Fashion Product Images (Small) de Kaggle |

`--dataset` elige el catálogo y `--descriptor` limita el cálculo a un descriptor. Si omitís `--descriptor`, se calculan los cuatro. El primer uso de DINOv2 necesita descargar el modelo de Hugging Face si todavía no está en caché. Las bases vigentes se reutilizan y se guardan en `bin/featurebases`.

### Fashion

Descargá [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) y extraelo en `Datasets/Fashion`. El proyecto también reconoce `Datasets/Fashion/myntradataset/images`. Podés descargarlo desde la terminal con la CLI de Kaggle.

```sh
python -m pip install kaggle
kaggle datasets download paramaggarwal/fashion-product-images-small -p Datasets/Fashion --unzip
python -m src.calcular_bases --dataset fashion --descriptor autocorrelograma --procesos 4
```

Con Fashion instalado, `python -m src.calcular_bases` prepara las bases de los tres catálogos. Usá `python -m src.calcular_bases -h` para ver las opciones.

## Benchmark de consultas individuales

Este ejemplo usa la base de histogramas de la primera consulta.

```sh
python -m src.benchmarks --dataset paletas --descriptor histograma --query Queries/fotoEze1.jpg --json benchmark.json
```

Podés repetir `--dataset`, `--descriptor` y `--query`. Sin `--query`, el benchmark toma una muestra del propio catálogo. En ese caso, los aciertos top-k indican cuántas imágenes recuperaron su propio archivo entre los primeros resultados. Con una foto externa como la del ejemplo, el benchmark mide la latencia y muestra los resultados recuperados. Las bases faltantes o desactualizadas aparecen como omitidas.

## Ejemplo de recuperación

La consulta es [la foto original del archivo](archive/images_compressed/00003aeb-ace5-43bf-9a0c-dc31a03e9cd2.jpg). La respuesta esperada es su variante azul, `00003aeb-ace5-43bf-9a0c-dc31a03e9cd2v1.jpg`, en `Datasets/PrendasPaletas`.

| Descriptor | Puesto histórico de la variante azul entre 17.271 imágenes |
| --- | ---: |
| Histograma | 300 |
| Correlograma | 1024 |
| Autocorrelograma | 30 |
| DINOv2 | 3 |

Los puestos de correlograma y autocorrelograma corresponden a la versión RGB anterior. Para consultar con las bases actuales, ejecutá `python -m src.calcular_bases --dataset paletas` y seleccioná esas dos fotos en el notebook. El puesto de la respuesta esperada se calcula sobre el ranking completo. **Top K** controla cuántas miniaturas se muestran.

## Experimentación y pruebas

La app de cámara permite consultar en vivo o sacar una foto. Elegí un catálogo y un descriptor con la base ya calculada.

```sh
python -m src.app_camara
```

El [notebook](src/consulta_imagenes.ipynb) también permite evaluar un lote de pares de consulta y respuesta esperada. Después de ejecutar y guardar el notebook, podés exportarlo a HTML y correr las pruebas desde la raíz del repo.

```sh
python -m nbconvert --to html src/consulta_imagenes.ipynb
python -m unittest discover -v
```

## Implementación

[src/descriptores.py](src/descriptores.py) calcula los descriptores y [src/comparador.py](src/comparador.py) ordena los resultados y calcula las métricas. [src/aumentador_de_imagenes.py](src/aumentador_de_imagenes.py) genera los catálogos Hue y Paletas.
