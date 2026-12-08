Provisorio 
(python 3.14.4)
En una terminal crear un venv de python (python3 -m venv venv) y activarlo (source venv/bin/activate). Luego instalar las dependencias necesarias con python -m pip install -r requirements.txt.

Desde la raíz del proyecto, ejecutá los módulos con el entorno virtual activo.

```sh
python -m src.main --transformacion luminosidad
python -m src.aumentador_de_imagenes --transformacion hue
python -m unittest discover -v
```

El notebook de búsqueda está en `src/consulta_imagenes.ipynb`. Los descriptores se calculan con `calcular_correlograma`, `calcular_autocorrelograma`, `calcular_histograma` y `calcular_dinov2` de `src.descriptores`.

## Búsqueda con DINOv2


```sh
python -m src.main --transformacion luminosidad --descriptor dinov2
```

### GPU AMD en Windows

Para acelerar DINOv2 en una Radeon RX 9060 o RX 9060 XT (`gfx1200`), instalá una compilación de PyTorch con ROCm en el mismo entorno virtual que usa el notebook. Consultá la [matriz de ROCm para el driver y la versión de Windows](https://rocm.docs.amd.com/en/docs-10.2.0/compatibility/compatibility-matrix.html#system-requirements-and-information) y seguí la [instalación de PyTorch de AMD](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?rocm-ver=10.2.0), seleccionando Windows y tu GPU. La entrada `torch` de `requirements.txt` acepta la compilación de ROCm una vez instalada.

PyTorch usa el nombre de dispositivo `cuda` tanto para NVIDIA como para AMD con ROCm. Con el entorno virtual activo, verificá que `HIP` muestre una versión y que `GPU` muestre tu Radeon.

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('HIP:', torch.version.hip); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```
