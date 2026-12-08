Provisorio 
(python 3.14.4)
En una terminal crear un venv de python (python3 -m venv venv) y activarlo (source venv/bin/activate). Luego instalar las dependencias necesarias con python -m pip install -r requirements.txt.

Desde la raíz del proyecto, ejecutá los módulos con el entorno virtual activo.

```sh
python -m src.main --dataset paletas
python -m src.aumentador_de_imagenes --transformacion hue
python -m unittest discover -v
```

## Datasets

| Opción de `--dataset` | Carpeta |
| --- | --- |
| `paletas` (predeterminada) | `Datasets/PrendasPaletas` |
| `hue` | `Datasets/PrendasHue` |
| `fashion` | `Datasets/Fashion/images` |

Para usar Fashion, descargá [Fashion Product Images (Small)](https://www.kaggle.com/paramaggarwal/fashion-product-images-small/notebooks) y extraelo en `Datasets/Fashion`. También se admite `Datasets/Fashion/myntradataset/images`. Se indexan las fotos tal como vienen en la carpeta. Las bases se guardan en `bin/featurebases/fashion`.

```sh
python -m src.main --dataset fashion --descriptor histograma
```

Para calcular los tres descriptores clásicos, omití `--descriptor`. En `src/consulta_imagenes.ipynb`, elegí `dataset = "fashion"`, `"hue"` o `"paletas"` y volvé a ejecutar la celda de configuración. La búsqueda y la evaluación por lotes usan las bases calculadas para ese catálogo.


## Búsqueda con DINOv2


```sh
python -m src.main --dataset paletas --descriptor dinov2
```
