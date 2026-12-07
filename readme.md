Provisorio 
(python 3.14.4)
En una terminal crear un venv de python (python3 -m venv venv) y activarlo (source venv/bin/activate). Luego instalar las dependencias necesarias con pip install -r requirements.txt.

Desde la raíz del proyecto, ejecutá los módulos con el entorno virtual activo.

```sh
python -m src.main --transformacion luminosidad
python -m src.aumentador_de_imagenes --transformacion hue
python -m unittest discover -v
```

El notebook de búsqueda está en `src/consulta_imagenes.ipynb`. Los descriptores se calculan con `calcular_correlograma`, `calcular_autocorrelograma` y `calcular_histograma` de `src.descriptores`.


