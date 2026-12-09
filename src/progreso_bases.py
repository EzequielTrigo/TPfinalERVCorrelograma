from dataclasses import dataclass
from math import ceil
from time import monotonic

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text


def _duracion(segundos):
    """Horas, minutos, segundos"""
    if segundos is None:
        return "--:--:--"
    horas, resto = divmod(max(0, int(segundos)), 3600)
    minutos, segundos = divmod(resto, 60)
    return f"{horas:02d}:{minutos:02d}:{segundos:02d}"


@dataclass
class _Fila:
    estado: str = "Pendiente"
    hechas: int = 0
    inicio: float | None = None
    inicio_calculo: float | None = None
    fin: float | None = None
    ultimo_hito: int = 0
    reutilizadas: int = 0


class ProgresoBases:
    def __init__(self, dataset, descriptores, cantidad):
        self.dataset = dataset
        self.cantidad = cantidad
        self.filas = {nombre: _Fila() for nombre in descriptores}
        self.inicio = monotonic()
        self.activo = None
        self.consola = Console()
        self.live = (
            Live(get_renderable=self._tabla, console=self.consola, refresh_per_second=4)
            if self.consola.is_terminal and self.consola.is_interactive
            else None
        )

    def __enter__(self):
        if self.live:
            self.live.start(refresh=True)
        else:
            self.consola.print(
                f"Bases de características · {self.dataset}", highlight=False
            )
        return self

    def __exit__(self, tipo, error, traceback):
        if error is not None and self.activo is not None:
            estado = "Cancelada" if isinstance(error, KeyboardInterrupt) else "Error"
            self._terminar(self.activo, estado)
        if self.live:
            self.live.stop()
        else:
            self.consola.print(self._resumen(monotonic()))

    def verificar(self, nombre):
        self.activo = nombre
        self.filas[nombre].inicio = monotonic()
        self._estado(nombre, "Verificando")

    def copiar(self, nombre, reutilizadas):
        self.consola.print(
            f"{self._etiqueta(nombre)} · {reutilizadas:,} reutilizadas · "
            f"{self.cantidad - reutilizadas:,} por calcular",
            highlight=False,
        )
        self._estado(nombre, "Copiando")

    def calcular(self, nombre, *, reutilizadas=0):
        fila = self.filas[nombre]
        fila.inicio_calculo = monotonic()
        fila.reutilizadas = reutilizadas
        fila.hechas = reutilizadas
        self._estado(nombre, "Calculando")

    def avanzar(self, nombre, hechas):
        fila = self.filas[nombre]
        fila.hechas = hechas
        hito = hechas * 10 // self.cantidad
        if not self.live and hito > fila.ultimo_hito and hechas < self.cantidad:
            fila.ultimo_hito = hito
            self._imprimir(nombre)

    def guardar(self, nombre):
        self._estado(nombre, "Guardando")

    def lista(self, nombre, *, cache=False):
        self.filas[nombre].hechas = self.cantidad
        self._terminar(nombre, "En caché" if cache else "Lista")

    def _terminar(self, nombre, estado):
        self.filas[nombre].fin = monotonic()
        self.activo = None
        self._estado(nombre, estado)

    def _estado(self, nombre, estado):
        self.filas[nombre].estado = estado
        if not self.live:
            self._imprimir(nombre)

    def _valores(self, fila, ahora):
        transcurrido = (
            None if fila.inicio is None else (fila.fin or ahora) - fila.inicio
        )
        restante = None
        if fila.hechas == self.cantidad:
            restante = 0
        elif fila.estado == "Calculando" and fila.hechas > fila.reutilizadas:
            velocidad = (fila.hechas - fila.reutilizadas) / max(ahora - fila.inicio_calculo, 0.001)
            restante = ceil((self.cantidad - fila.hechas) / velocidad)
        return (
            f"{fila.hechas / self.cantidad:6.1%}",
            f"{fila.hechas:,}/{self.cantidad:,}",
            _duracion(transcurrido),
            _duracion(restante),
        )

    def _imprimir(self, nombre):
        fila = self.filas[nombre]
        porcentaje, imagenes, transcurrido, restante = self._valores(fila, monotonic())
        self.consola.print(
            f"{self._etiqueta(nombre)} · {fila.estado} | {porcentaje} | {imagenes} imágenes | "
            f"Transcurrido {transcurrido} | Restante {restante}",
            highlight=False,
            soft_wrap=True,
        )

    def _resumen(self, ahora):
        listas = sum(
            fila.estado in ("Lista", "En caché") for fila in self.filas.values()
        )
        avance = sum(fila.hechas for fila in self.filas.values()) / (
            len(self.filas) * self.cantidad
        )
        return Text(
            f"{listas}/{len(self.filas)} bases listas · Avance {avance:.1%} · "
            f"Total {_duracion(ahora - self.inicio)}"
        )

    @staticmethod
    def _etiqueta(nombre):
        return "DINOv2" if nombre == "dinov2" else nombre.capitalize()

    def _tabla(self):
        ahora = monotonic()
        titulo = Text(f"Bases de características · {self.dataset}", style="bold")
        ancho = self.consola.width
        mostrar_barra = ancho >= 98
        tabla = Table(
            title=titulo,
            caption=self._resumen(ahora),
            caption_justify="left",
            box=box.SIMPLE_HEAD,
            pad_edge=False,
            width=min(ancho, 105),
        )
        tabla.add_column("Descriptor", style="bold", overflow="fold")
        tabla.add_column("Estado", overflow="fold")
        if mostrar_barra:
            tabla.add_column("", width=12)
        tabla.add_column("%", justify="right")
        tabla.add_column("Imágenes", justify="right", overflow="fold")
        tabla.add_column("Tiempo" if ancho < 92 else "Transcurrido", justify="right")
        tabla.add_column("Restante", justify="right")
        colores = {
            "Pendiente": "dim",
            "Verificando": "cyan",
            "Copiando": "cyan",
            "Calculando": "cyan",
            "Guardando": "yellow",
            "En caché": "green",
            "Lista": "green",
            "Error": "red",
            "Cancelada": "yellow",
        }
        for nombre, fila in self.filas.items():
            estado = fila.estado
            celdas = [self._etiqueta(nombre), Text(estado, style=colores[estado])]
            if mostrar_barra:
                celdas.append(
                    ProgressBar(
                        total=self.cantidad,
                        completed=fila.hechas,
                        pulse=estado in ("Verificando", "Copiando")
                        or (estado == "Calculando" and fila.hechas == 0),
                        complete_style="cyan",
                        finished_style="green",
                    )
                )
            tabla.add_row(*celdas, *self._valores(fila, ahora))
        if mostrar_barra:
            return tabla
        total = len(self.filas) * self.cantidad
        hechas = sum(fila.hechas for fila in self.filas.values())
        return Group(
            tabla,
            ProgressBar(
                total=total,
                completed=hechas,
                width=min(ancho, 78),
                pulse=self.activo is not None and hechas == 0,
                complete_style="cyan",
                finished_style="green",
            ),
        )
