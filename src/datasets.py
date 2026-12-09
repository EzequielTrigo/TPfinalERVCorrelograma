import os
from pathlib import Path
from warnings import warn


RUTA_FEATURE_BASES = Path("bin/featurebases")
DATASET_PREDETERMINADO = "paletas"
CARPETAS_AUMENTADAS = {
    "hue": Path("Datasets/PrendasHue"),
    "paletas": Path("Datasets/PrendasPaletas"),
}
DATASETS = {**CARPETAS_AUMENTADAS, "fashion": Path("Datasets/Fashion/images")}
CARPETAS_LEGACY = {
    "hue": Path("imagenesAumentadas"),
    "paletas": Path("imagenesAumentadasLuminosidad"),
}
EXTENSIONES_HEIF = {".heic", ".heif"}
EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"} | EXTENSIONES_HEIF


def normalizar_dataset(nombre):
    nombre = nombre.casefold()
    return "paletas" if nombre == "luminosidad" else nombre


def _mover_carpeta(raiz, origen, destino):
    origen, destino = raiz / origen, raiz / destino
    if not origen.is_dir():
        return
    if not all(ruta.resolve().is_relative_to(raiz) for ruta in (origen, destino)):
        raise ValueError(f"La migración debe quedar dentro de {raiz}")
    if destino.exists() or destino.is_symlink():
        warn(f"Ya existe {destino}. Se conserva la carpeta anterior en {origen}.")
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    try:
        origen.rename(destino)
    except FileNotFoundError:
        if not destino.is_dir() or origen.exists():
            raise
    else:
        print(f"Migrado {origen.relative_to(raiz)} a {destino.relative_to(raiz)}")


def migrar_datasets(raiz=Path("."), *, dataset=None):
    """Migra las carpetas locales y la caché de paletas conservando sus archivos."""
    raiz = Path(raiz).resolve()
    for nombre, origen in CARPETAS_LEGACY.items():
        if dataset is None or dataset == nombre:
            _mover_carpeta(raiz, origen, CARPETAS_AUMENTADAS[nombre])
    if dataset in (None, "paletas") and not (raiz / CARPETAS_LEGACY["paletas"]).exists():
        _mover_carpeta(
            raiz, RUTA_FEATURE_BASES / "luminosidad", RUTA_FEATURE_BASES / "paletas"
        )


def carpeta_dataset(dataset, raiz=Path(".")):
    dataset = normalizar_dataset(dataset)
    if dataset not in DATASETS:
        raise ValueError(f"Dataset desconocido: {dataset!r}")
    migrar_datasets(raiz, dataset=dataset)
    carpeta = raiz / DATASETS[dataset]
    if dataset == "fashion" and not carpeta.is_dir():
        # Algunas extracciones de Kaggle incluyen el directorio myntradataset.
        carpeta_anidada = carpeta.parent / "myntradataset" / "images"
        if carpeta_anidada.is_dir():
            return carpeta_anidada
    return carpeta


def inventario_dataset(carpeta):
    if not carpeta.is_dir():
        raise FileNotFoundError(f"No se encontró el dataset en {carpeta}.")
    # Las bases existentes asignan sus filas según el orden del directorio.
    ultima_modificacion = carpeta.stat().st_mtime_ns
    imagenes = []
    registros = []
    with os.scandir(carpeta) as entradas:
        for entrada in entradas:
            if Path(entrada.name).suffix.casefold() in EXTENSIONES_IMAGEN and entrada.is_file():
                estado = entrada.stat()
                imagenes.append(Path(entrada.path))
                registros.append((entrada.name, estado.st_size, estado.st_mtime_ns))
                ultima_modificacion = max(ultima_modificacion, estado.st_mtime_ns)
    return imagenes, registros, ultima_modificacion


def archivos_dataset(carpeta):
    imagenes, _, ultima_modificacion = inventario_dataset(carpeta)
    return imagenes, ultima_modificacion


if __name__ == "__main__":
    migrar_datasets()
