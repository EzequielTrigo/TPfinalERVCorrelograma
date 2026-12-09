import json
import os
import tempfile


def firma_base(estado):
    return f"{estado.st_mtime_ns}:{estado.st_size}"


def leer_manifiesto(archivo, firma):
    """Devuelve los registros en orden de fila. None identifica una base antigua."""
    try:
        with archivo.with_suffix(".json").open(encoding="utf-8") as fuente:
            datos = json.load(fuente)
        if datos["version"] != 1:
            raise ValueError("Versión desconocida.")
        registros = [tuple(registro) for registro in datos["generaciones"][firma]]
        if any(
            len(registro) != 3
            or not isinstance(registro[0], str)
            or not all(isinstance(valor, int) for valor in registro[1:])
            for registro in registros
        ) or len({registro[0] for registro in registros}) != len(registros):
            raise ValueError("Filas inválidas.")
        return registros
    except FileNotFoundError:
        return None
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"El manifiesto no corresponde a la base {archivo}.") from error


def guardar_manifiesto(archivo, generaciones):
    destino = archivo.with_suffix(".json")
    temporal = tempfile.NamedTemporaryFile(
        dir=destino.parent, suffix=".json", mode="w", encoding="utf-8", delete=False,
    )
    try:
        with temporal:
            json.dump({"version": 1, "generaciones": generaciones}, temporal)
        os.replace(temporal.name, destino)
    finally:
        if os.path.exists(temporal.name):
            os.unlink(temporal.name)
