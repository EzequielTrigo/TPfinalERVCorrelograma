"""Amplía un catálogo de prendas y busca imágenes similares desde la cámara."""

import os
import tkinter as tk
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from queue import Empty, Queue
from shutil import copyfile
from sys import platform
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from time import perf_counter
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4

import cv2
import numpy as np
from cv2_enumerate_cameras import enumerate_cameras, supported_backends
from PIL import Image, ImageOps, ImageTk

from .calcular_bases import DESCRIPTORES, abrir_base, cargar_bases, ruta_base
from .comparador import query
from .datasets import DATASETS, EXTENSIONES_IMAGEN, carpeta_dataset, inventario_dataset
from .imagenes import leer_imagen


RAIZ = Path(__file__).resolve().parents[1]
MAX_RESULTADOS = 10
FILTRO_IMAGENES = [("Imágenes", tuple(f"*{ext}" for ext in sorted(EXTENSIONES_IMAGEN)))]


@dataclass(frozen=True)
class AltaCatalogo:
    dataset: str
    descriptor: str
    origen: Path | np.ndarray


def guardar_en_catalogo(dataset, origen, *, raiz):
    carpeta = carpeta_dataset(dataset, raiz)
    es_archivo = isinstance(origen, Path)
    extension = origen.suffix.casefold() if es_archivo else ".png"
    if extension not in EXTENSIONES_IMAGEN:
        raise ValueError("El formato de imagen no está admitido.")
    prefijo = "importada" if es_archivo else "camara"
    destino = carpeta / f"{prefijo}-{uuid4().hex}{extension}"
    carpeta.parent.mkdir(parents=True, exist_ok=True)
    # El inventario solo debe ver la imagen una vez escrita y validada.
    with NamedTemporaryFile(dir=carpeta.parent, suffix=extension, delete=False) as archivo:
        temporal = Path(archivo.name)
    try:
        if es_archivo:
            copyfile(origen, temporal)
            leer_imagen(temporal)
        else:
            ok, codificada = cv2.imencode(extension, origen)
            if not ok:
                raise ValueError("No se pudo codificar el recorte.")
            temporal.write_bytes(codificada.tobytes())
        carpeta.mkdir(exist_ok=True)
        os.replace(temporal, destino)
    finally:
        temporal.unlink(missing_ok=True)
    return destino


def abrir_catalogo(dataset, descriptor, *, raiz):
    carpeta = carpeta_dataset(dataset, raiz)
    archivo = ruta_base(dataset, descriptor, raiz=raiz)
    rutas, registros, fecha = inventario_dataset(carpeta)
    if not rutas:
        raise ValueError(f"El catálogo {dataset} está vacío.")
    try:
        base = abrir_base(archivo, len(rutas), fecha, registros=registros)
    except (FileNotFoundError, EOFError, ValueError):
        cargar_bases(procesos=1, dataset=dataset, descriptor=descriptor, raiz=raiz)
        # Volvé a comprobar que las rutas correspondan a la base publicada.
        rutas, registros, fecha = inventario_dataset(carpeta)
        base = abrir_base(archivo, len(rutas), fecha, registros=registros)
    return rutas, base


def tema_oscuro(ventana):
    fondo, panel, texto = "#151922", "#202734", "#eef2f8"
    borde, acento = "#3a4658", "#82e2ad"
    ventana.configure(background=fondo)
    estilo = ttk.Style(ventana)
    estilo.theme_use("clam")
    estilo.configure(".", background=fondo, foreground=texto)
    estilo.configure("Vista.TLabel", background="#10141b", foreground="#bdc9d8")
    estilo.configure("Correcta.TLabel", foreground=acento)
    estilo.configure("TCombobox", fieldbackground=panel, arrowcolor=texto, bordercolor=borde)
    estilo.map(
        "TCombobox", fieldbackground=[("readonly", panel)],
        selectbackground=[("readonly", panel)], selectforeground=[("readonly", texto)],
    )
    estilo.configure("TButton", background=panel, bordercolor=borde, padding=(10, 5))
    estilo.map("TButton", background=[("active", borde)])
    estilo.configure("Camara.TButton", background=acento, foreground="#14251c")
    estilo.map(
        "Camara.TButton", background=[("disabled", panel), ("active", "#b0f3ce")],
        foreground=[("disabled", "#9aa9bb")],
    )
    ventana.option_add("*TCombobox*Listbox.background", panel)
    ventana.option_add("*TCombobox*Listbox.foreground", texto)
    ventana.option_add("*TCombobox*Listbox.selectBackground", borde)
    ventana.option_add("*TCombobox*Listbox.selectForeground", texto)
    ventana.option_add("*Scale.background", fondo)
    ventana.option_add("*Scale.foreground", texto)
    ventana.option_add("*Scale.activeBackground", borde)
    ventana.option_add("*Scale.troughColor", panel)
    ventana.option_add("*Scale.highlightThickness", 0)
    if platform == "win32":
        ventana.after_idle(lambda: colorear_barra_windows(ventana, fondo, texto))


def colorear_barra_windows(ventana, fondo, texto):
    from ctypes import byref, sizeof, windll
    from ctypes.wintypes import DWORD, HWND

    marco = HWND(int(ventana.wm_frame(), 0))
    for atributo, hexadecimal in ((35, fondo), (36, texto)):
        color = DWORD(int.from_bytes(bytes.fromhex(hexadecimal[1:]), "little"))
        windll.dwmapi.DwmSetWindowAttribute(marco, atributo, byref(color), sizeof(color))


def detectar_camaras():
    backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if platform == "win32" else supported_backends
    grupos = {}
    for backend in backends:
        for camara in enumerate_cameras(backend):
            ruta = (camara.path or "").casefold().removeprefix("@device:pnp:").partition("#{")[0]
            identidad = ruta or (camara.backend, camara.index)
            nombre, opciones = grupos.setdefault(identidad, (camara.name, []))
            opciones.append((camara.index, camara.backend))

    dispositivos = {}
    for nombre, opciones in grupos.values():
        etiqueta = nombre
        numero = 2
        while etiqueta in dispositivos:
            etiqueta = f"{nombre} ({numero})"
            numero += 1
        dispositivos[etiqueta] = tuple(opciones)
    return dispositivos


def abrir_camara(opciones):
    for indice, backend in opciones:
        captura = None
        primer_fotograma = None
        try:
            captura = cv2.VideoCapture(indice, backend)
            if captura.isOpened():
                for _ in range(4):
                    ok, imagen = captura.read()
                    if ok and imagen is not None:
                        primer_fotograma = imagen
                        return captura, primer_fotograma
        except cv2.error:
            pass
        finally:
            if captura is not None and primer_fotograma is None:
                captura.release()
    return None, None


def recorte_centrado(imagen, porcentaje):
    alto, ancho = imagen.shape[:2]
    lado = max(1, min(alto, ancho) * porcentaje // 100)
    x, y = (ancho - lado) // 2, (alto - lado) // 2
    return x, y, lado


@lru_cache(maxsize=64)
def leer_miniatura(ruta):
    try:
        imagen = leer_imagen(ruta)
    except ValueError:
        return None
    if max(imagen.shape[:2]) <= 480:
        return imagen
    alto, ancho = imagen.shape[:2]
    escala = 480 / max(alto, ancho)
    return cv2.resize(
        imagen, (max(1, round(ancho * escala)), max(1, round(alto * escala))),
        interpolation=cv2.INTER_AREA,
    )


class AppCamara:
    def __init__(self, ventana):
        self.ventana = ventana
        tema_oscuro(ventana)
        ventana.title("Buscador de prendas")
        ventana.minsize(720, 460)
        ventana.geometry("980x630")

        self.fin = Event()
        self.sesion_camara = (0, None)
        self.dispositivos = {}
        self.detecciones = Queue()
        self.fotograma = (0, None, "")
        self.ultimo_fotograma = None
        self.vista_anterior = None
        self.revision = 0
        self.trabajos = Queue()
        self.resultados = Queue()
        self.altas = Queue()
        self.alta_pendiente = False
        self.ocupada = False
        self.proxima_consulta = 0
        self.ultimos_resultados = ()
        self.cantidad_visible = 0
        self.foto_capturada = None
        self.consulta_foto_pendiente = False
        self.ranking_foto = None
        self.respuesta_esperada = None

        self.camara = tk.StringVar()
        self.dataset = tk.StringVar(value="Fashion")
        self.descriptor = tk.StringVar(value="DINOv2")
        self.frecuencia = tk.StringVar(value="5")
        self.recorte = tk.StringVar(value="70")
        self.top_k = tk.IntVar(value=3)
        self.modo = tk.StringVar(value="En vivo")

        contenido = ttk.Frame(ventana, padding=16)
        contenido.pack(fill="both", expand=True)
        camaras = ttk.Frame(contenido)
        camaras.pack(fill="x")
        ttk.Label(camaras, text="Dispositivo").grid(row=0, column=0, sticky="w")
        self.selector_camara = ttk.Combobox(
            camaras, textvariable=self.camara, state="disabled", width=34,
        )
        self.selector_camara.grid(row=1, column=0, sticky="ew", padx=(0, 8))
        self.selector_camara.bind("<<ComboboxSelected>>", self.cambiar_camara)
        self.boton_actualizar = ttk.Button(camaras, text="Buscar cámaras", command=self.refrescar_camaras)
        self.boton_actualizar.grid(row=1, column=1, padx=(0, 8))
        self.boton_camara = ttk.Button(
            camaras, text="Iniciar cámara", style="Camara.TButton",
            state="disabled", command=self.alternar_camara,
        )
        self.boton_camara.grid(row=1, column=2)
        self.boton_foto = ttk.Button(
            camaras, text="Sacar foto", state="disabled", command=self.alternar_foto,
        )
        self.boton_foto.grid(row=1, column=3, padx=(8, 0))
        camaras.columnconfigure(0, weight=1)

        controles = ttk.Frame(contenido, padding=(0, 10, 0, 0))
        controles.pack(fill="x")
        opciones = (
            ("Modo", self.modo, ("En vivo", "Foto"), self.cambiar_modo),
            ("Catálogo", self.dataset, [nombre.capitalize() for nombre in DATASETS], self.cambiar_catalogo),
            ("Descriptor", self.descriptor, [
                "DINOv2" if nombre == "dinov2" else nombre.capitalize() for nombre in DESCRIPTORES
            ], self.invalidar_busqueda),
            ("Consultas/s", self.frecuencia, (1, 2, 5, 10, 15), self.cambiar_frecuencia),
            ("Recorte (%)", self.recorte, (40, 50, 60, 70, 80, 90, 100), self.invalidar_busqueda),
        )
        for columna, (titulo, variable, valores, cambiar) in enumerate(opciones):
            ttk.Label(controles, text=titulo).grid(row=0, column=columna, sticky="w", padx=(0, 12))
            selector = ttk.Combobox(
                controles, textvariable=variable, values=list(valores), state="readonly",
                width=max(5, max(len(str(valor)) for valor in valores)),
            )
            selector.grid(row=1, column=columna, sticky="w", padx=(0, 12))
            selector.bind("<<ComboboxSelected>>", cambiar)
        ttk.Label(controles, text="Resultados (top k)").grid(row=0, column=len(opciones), sticky="w")
        self.slider_resultados = tk.Scale(
            controles, from_=1, to=MAX_RESULTADOS, orient="horizontal", length=120,
            variable=self.top_k, resolution=1,
        )
        self.slider_resultados.grid(row=1, column=len(opciones), sticky="w")

        alta = ttk.Frame(contenido, padding=(0, 10, 0, 0))
        alta.pack(fill="x")
        self.boton_importar = ttk.Button(alta, text="Importar al catálogo…", command=self.importar_imagen)
        self.boton_importar.pack(side="left", padx=(0, 8))
        self.boton_agregar = ttk.Button(
            alta, text="Añadir recorte al catálogo", state="disabled", command=self.agregar_recorte,
        )
        self.boton_agregar.pack(side="left", padx=(0, 8))
        self.estado_alta = ttk.Label(alta, wraplength=380)
        self.estado_alta.pack(side="left", fill="x", expand=True)

        self.vistas = ttk.Frame(contenido, padding=(0, 16, 0, 0))
        self.vistas.pack(fill="both", expand=True)
        self.vistas.columnconfigure(0, weight=3, uniform="vistas")
        self.vistas.columnconfigure(1, weight=2, uniform="vistas")
        self.vistas.rowconfigure(1, weight=1)
        ttk.Label(self.vistas, text="Cámara").grid(row=0, column=0, sticky="w")
        encabezado_resultados = ttk.Frame(self.vistas)
        encabezado_resultados.grid(row=0, column=1, sticky="ew", pady=(0, 4))
        ttk.Label(encabezado_resultados, text="Prendas más similares").pack(side="left")
        self.boton_elegir = ttk.Button(
            encabezado_resultados, text="Elegir del catálogo…", command=self.elegir_respuesta,
            state="disabled",
        )
        self.boton_elegir.pack(side="right", padx=(4, 0))
        self.vista_camara = ttk.Label(self.vistas, style="Vista.TLabel", anchor="center", text="Cámara detenida")
        self.vista_camara.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        self.galeria = ttk.Frame(self.vistas)
        self.galeria.grid(row=1, column=1, sticky="nsew")
        self.galeria.grid_propagate(False)
        self.vista_vacia = ttk.Label(
            self.galeria, style="Vista.TLabel", anchor="center", text="Esperando una consulta",
        )
        self.vista_vacia.place(relwidth=1, relheight=1)
        self.tarjetas = []
        for indice in range(MAX_RESULTADOS):
            tarjeta = ttk.Frame(self.galeria)
            tarjeta.columnconfigure(0, weight=1)
            tarjeta.rowconfigure(0, weight=1)
            foto = ttk.Label(tarjeta, style="Vista.TLabel", anchor="center")
            foto.grid(row=0, column=0, sticky="nsew")
            leyenda = ttk.Label(tarjeta, anchor="center", width=1)
            leyenda.grid(row=1, column=0, sticky="ew")
            for widget in (foto, leyenda):
                widget.bind("<Button-1>", lambda _evento, i=indice: self.marcar_resultado(i))
            self.tarjetas.append((tarjeta, foto, leyenda))
        self.galeria.bind("<Configure>", self.mostrar_resultados)
        self.estado_camara = ttk.Label(self.vistas, wraplength=400)
        self.estado_busqueda = ttk.Label(self.vistas, wraplength=320, justify="left")
        self.estado_camara.grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.estado_busqueda.grid(row=2, column=1, sticky="w", pady=(8, 0))

        self.evaluacion = ttk.Frame(contenido)
        self.evaluacion.columnconfigure(1, weight=1)
        miniatura = ttk.Frame(self.evaluacion, width=64, height=64)
        miniatura.grid(row=0, column=0, rowspan=2, padx=(0, 10))
        miniatura.pack_propagate(False)
        self.vista_esperada = ttk.Label(miniatura, style="Vista.TLabel", anchor="center")
        self.vista_esperada.pack(fill="both", expand=True)
        self.titulo_evaluacion = ttk.Label(self.evaluacion, text="Respuesta correcta", style="Correcta.TLabel", width=1)
        self.titulo_evaluacion.grid(row=0, column=1, sticky="sew")
        self.estado_evaluacion = ttk.Label(self.evaluacion, wraplength=390, justify="left")
        self.estado_evaluacion.grid(row=1, column=1, sticky="nw")
        self.boton_quitar = ttk.Button(self.evaluacion, text="Quitar", command=lambda: self.marcar_respuesta(None))
        self.boton_quitar.grid(row=0, column=2, rowspan=2, padx=(8, 0))
        self.top_k.trace_add("write", self.cambiar_top_k)

        ventana.protocol("WM_DELETE_WINDOW", self.cerrar)
        Thread(target=self.capturar, daemon=True).start()
        Thread(target=self.buscar, daemon=True).start()
        self.refrescar_camaras()
        ventana.after(30, self.actualizar)

    def refrescar_camaras(self):
        self.boton_actualizar.state(["disabled"])
        if self.sesion_camara[1] is None:
            self.estado_camara.configure(text="Buscando cámaras…")
        Thread(target=self.enumerar_dispositivos, daemon=True).start()

    def enumerar_dispositivos(self):
        try:
            self.detecciones.put((detectar_camaras(), ""))
        except (OSError, RuntimeError, cv2.error) as error:
            self.detecciones.put((None, str(error)))

    def aplicar_dispositivos(self, dispositivos, error):
        self.boton_actualizar.state(["!disabled"])
        if dispositivos is None:
            self.estado_camara.configure(text=f"No se pudieron buscar cámaras. {error}")
            return
        self.dispositivos = dispositivos
        self.selector_camara.configure(values=list(dispositivos), state="readonly" if dispositivos else "disabled")
        if self.camara.get() not in dispositivos:
            if self.sesion_camara[1] is not None:
                self.solicitar_camara(None)
            self.camara.set(next(iter(dispositivos), ""))
        self.boton_camara.configure(state="normal" if dispositivos else "disabled")
        if self.sesion_camara[1] is None:
            mensaje = "Iniciá la cámara para encuadrar una prenda."
            if not dispositivos:
                mensaje = "No se detectaron cámaras. Conectá una y pulsá Buscar cámaras."
            self.estado_camara.configure(text=mensaje)

    def capturar(self):
        captura = None
        version = None
        try:
            while not self.fin.wait(0.03 if captura is None else 0):
                nueva_version, nombre = self.sesion_camara
                if nueva_version != version:
                    if captura is not None:
                        captura.release()
                        captura = None
                    version = nueva_version
                    if nombre is not None:
                        captura, imagen = abrir_camara(self.dispositivos.get(nombre, ()))
                        if captura is None:
                            self.fotograma = (
                                version, None,
                                f"No se pudo abrir {nombre}. Revisá los permisos o cerrá otras apps que estén usando la cámara.",
                            )
                            continue
                        self.fotograma = (version, imagen, "")

                if captura is not None:
                    try:
                        ok, imagen = captura.read()
                    except cv2.error:
                        ok, imagen = False, None
                    if ok and imagen is not None:
                        self.fotograma = (version, imagen, "")
                    else:
                        self.fotograma = (version, None, f"Se interrumpió la señal de {nombre}.")
                        captura.release()
                        captura = None
        finally:
            if captura is not None:
                captura.release()

    def buscar(self):
        seleccion_actual = None
        rutas = base = None
        while not self.fin.is_set():
            try:
                trabajo = self.trabajos.get(timeout=0.1)
            except Empty:
                continue
            if isinstance(trabajo, AltaCatalogo):
                seleccion = (trabajo.dataset, trabajo.descriptor)
                ruta = None
                motivo = ""
                try:
                    ruta = guardar_en_catalogo(trabajo.dataset, trabajo.origen, raiz=RAIZ)
                    # Liberá el mapeo antes de reemplazar la base en Windows.
                    seleccion_actual = base = None
                    rutas, base = abrir_catalogo(*seleccion, raiz=RAIZ)
                    seleccion_actual = seleccion
                except Exception as error:
                    motivo = str(error) or type(error).__name__
                self.altas.put((trabajo, ruta, motivo))
                continue

            revision, dataset, descriptor, imagen, top_k = trabajo
            motivo = ""
            resultado = None
            try:
                seleccion = (dataset, descriptor)
                if seleccion != seleccion_actual:
                    seleccion_actual = None
                    base = None
                    rutas, base = abrir_catalogo(dataset, descriptor, raiz=RAIZ)
                    seleccion_actual = seleccion

                inicio = perf_counter()
                coincidencias = query(imagen, base, descriptor=descriptor, dbNames=rutas, top_k=top_k)
                milisegundos = (perf_counter() - inicio) * 1000
                ranking = None
                if top_k is None:
                    ranking = {
                        ruta: (puesto, distancia)
                        for puesto, (ruta, distancia) in enumerate(coincidencias, 1)
                    }
                resultado = ([
                    (ruta, distancia, leer_miniatura(ruta))
                    for ruta, distancia in coincidencias[:MAX_RESULTADOS]
                ], milisegundos, ranking)
            except FileNotFoundError:
                motivo = f"Falta el catálogo o la base de {dataset} / {descriptor}."
            except Exception as error:
                motivo = str(error) or type(error).__name__
            self.resultados.put((revision, resultado, motivo, base is not None))

    def importar_imagen(self):
        nombre = filedialog.askopenfilename(
            parent=self.ventana, title="Importar imagen al catálogo", filetypes=FILTRO_IMAGENES,
        )
        if nombre:
            self.solicitar_alta(Path(nombre))

    def agregar_recorte(self):
        imagen = self.ultimo_fotograma
        if imagen is not None:
            x, y, lado = recorte_centrado(imagen, int(self.recorte.get()))
            self.solicitar_alta(imagen[y:y + lado, x:x + lado].copy())

    def solicitar_alta(self, origen):
        if self.alta_pendiente:
            return
        dataset, descriptor = self.dataset.get(), self.descriptor.get()
        self.alta_pendiente = True
        self.actualizar_botones_alta()
        self.invalidar_busqueda()
        self.estado_alta.configure(text=f"Añadiendo imagen a {dataset} y actualizando {descriptor}…")
        self.trabajos.put_nowait(AltaCatalogo(dataset.casefold(), descriptor.casefold(), origen))

    def actualizar_botones_alta(self):
        self.boton_importar.configure(state="disabled" if self.alta_pendiente else "normal")
        puede_recortar = not self.alta_pendiente and self.ultimo_fotograma is not None
        self.boton_agregar.configure(state="normal" if puede_recortar else "disabled")

    def finalizar_alta(self, trabajo, ruta, error):
        self.alta_pendiente = False
        self.actualizar_botones_alta()
        dataset = trabajo.dataset.capitalize()
        if ruta is None:
            self.estado_alta.configure(text=f"No se pudo añadir la imagen a {dataset}. {error}")
        elif error:
            self.estado_alta.configure(text=f"Imagen guardada en {dataset}. No se pudo actualizar la base. {error}")
            seleccion = (self.dataset.get().casefold(), self.descriptor.get().casefold())
            if (trabajo.dataset, trabajo.descriptor) == seleccion:
                self.consulta_foto_pendiente = False
                self.proxima_consulta = perf_counter() + 10
        else:
            self.estado_alta.configure(text=f"Imagen añadida a {dataset}. Ya está disponible para consultas.")

    def alternar_camara(self):
        if self.sesion_camara[1] is not None:
            self.solicitar_camara(None)
        elif self.camara.get() in self.dispositivos:
            self.solicitar_camara(self.camara.get())

    def cambiar_camara(self, _evento):
        if self.sesion_camara[1] is not None:
            self.solicitar_camara(self.camara.get())

    def solicitar_camara(self, nombre):
        self.sesion_camara = (self.sesion_camara[0] + 1, nombre)
        self.ultimo_fotograma = None
        self.actualizar_botones_alta()
        self.vista_anterior = None
        self.boton_camara.configure(text="Iniciar cámara" if nombre is None else "Detener cámara")
        self.vista_camara.configure(image="", text="Cámara detenida" if nombre is None else "Abriendo cámara…")
        self.vista_camara.foto = None
        self.estado_camara.configure(text="Encuadrá una prenda dentro del recuadro.")
        self.reiniciar_foto()
        self.invalidar_busqueda()

    def reiniciar_foto(self):
        self.foto_capturada = None
        self.respuesta_esperada = None
        self.boton_foto.configure(text="Sacar foto", state="disabled")

    def cambiar_modo(self, _evento):
        self.reiniciar_foto()
        self.invalidar_busqueda()
        self.estado_camara.configure(text="Encuadrá una prenda dentro del recuadro.")

    def alternar_foto(self):
        if self.modo.get() != "Foto":
            return
        version, imagen, error = self.fotograma
        if self.sesion_camara[1] is None or version != self.sesion_camara[0] or error or imagen is None:
            return
        if self.foto_capturada is None:
            self.foto_capturada = imagen.copy()
            self.boton_foto.configure(text="Nueva foto")
            self.estado_camara.configure(text="Foto capturada.")
        else:
            self.reiniciar_foto()
        self.invalidar_busqueda()

    def invalidar_busqueda(self, _evento=None):
        self.revision += 1
        self.proxima_consulta = 0
        self.consulta_foto_pendiente = self.foto_capturada is not None
        self.ultimos_resultados = ()
        self.ranking_foto = None
        mensaje = "Esperando una consulta"
        if self.modo.get() == "Foto" and self.foto_capturada is None:
            mensaje = "Sacá una foto para elegir la respuesta correcta"
        self.vista_vacia.configure(text=mensaje, wraplength=240)
        self.mostrar_resultados()
        self.mostrar_evaluacion()
        self.estado_busqueda.configure(text="")

    def cambiar_catalogo(self, _evento):
        self.respuesta_esperada = None
        self.invalidar_busqueda()

    def cambiar_top_k(self, *_):
        self.proxima_consulta = 0
        self.mostrar_resultados()
        self.mostrar_evaluacion()

    def cambiar_frecuencia(self, _evento):
        self.proxima_consulta = 0

    def marcar_resultado(self, indice):
        if self.ranking_foto and indice < min(self.top_k.get(), len(self.ultimos_resultados)):
            self.marcar_respuesta(self.ultimos_resultados[indice][0])

    def elegir_respuesta(self):
        ranking = self.ranking_foto
        if not ranking:
            return
        primera = self.ultimos_resultados[0][0]
        nombre = filedialog.askopenfilename(
            parent=self.ventana, title="Elegir la prenda correcta del catálogo",
            initialdir=primera.parent,
            filetypes=FILTRO_IMAGENES,
        )
        if not nombre:
            return
        ruta = Path(nombre)
        if self.ranking_foto is not ranking:
            messagebox.showwarning(
                "La consulta cambió", "Volvé a elegir la prenda cuando la consulta esté lista.",
                parent=self.ventana,
            )
        elif ruta in ranking:
            self.marcar_respuesta(ruta)
        else:
            messagebox.showerror(
                "Prenda fuera del catálogo", "Elegí una imagen del catálogo que estás consultando.",
                parent=self.ventana,
            )

    def marcar_respuesta(self, ruta):
        self.respuesta_esperada = ruta
        imagen = leer_miniatura(ruta) if ruta is not None else None
        if imagen is None:
            self.vista_esperada.configure(image="", text="")
            self.vista_esperada.foto = None
        else:
            self.mostrar_imagen(self.vista_esperada, imagen, (64, 64))
        self.mostrar_resultados()
        self.mostrar_evaluacion()

    def mostrar_evaluacion(self):
        self.boton_elegir.configure(state="normal" if self.ranking_foto else "disabled")
        if not self.ranking_foto:
            self.evaluacion.pack_forget()
            return
        if not self.evaluacion.winfo_manager():
            self.evaluacion.pack(before=self.vistas, fill="x", pady=(12, 0))

        ruta = self.respuesta_esperada
        datos = self.ranking_foto.get(ruta)
        self.boton_quitar.configure(state="normal" if ruta is not None else "disabled")
        if datos is None:
            self.titulo_evaluacion.configure(text="Respuesta correcta")
            texto = "Marcá un resultado o elegí una imagen del catálogo."
            if ruta is not None:
                texto = f"{ruta.name} ya no está en esta base. Elegí otra imagen."
            self.estado_evaluacion.configure(text=texto)
            if ruta is None:
                self.vista_esperada.configure(image="", text="")
                self.vista_esperada.foto = None
            return

        puesto, distancia = datos
        top_k = self.top_k.get()
        mejor = self.ultimos_resultados[0][1]
        diferencia = distancia - mejor
        estado = "Dentro" if puesto <= top_k else "Fuera"
        orden = f"Puesto {puesto:,} de {len(self.ranking_foto):,} · {estado} del top {top_k}"
        comparacion = f"Distancia {distancia:.4g} · Primera {mejor:.4g} · Diferencia {diferencia:+.4g}"
        if puesto > 1 and diferencia == 0:
            comparacion += " (empate)"
        self.titulo_evaluacion.configure(text=f"Correcta · {ruta.name}")
        self.estado_evaluacion.configure(text=f"{orden}\n{comparacion}")

    def mostrar_imagen(self, etiqueta, imagen, tamano=None):
        foto = Image.fromarray(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
        if tamano is None:
            tamano = max(1, etiqueta.winfo_width()), max(1, etiqueta.winfo_height())
        foto = ImageOps.contain(foto, tamano)
        etiqueta.foto = ImageTk.PhotoImage(foto, master=self.ventana)
        etiqueta.configure(image=etiqueta.foto, text="")

    def mostrar_resultados(self, _evento=None):
        resultados = self.ultimos_resultados[:self.top_k.get()]
        cantidad = len(resultados)
        columnas = 1 if cantidad <= 2 else 2 if cantidad <= 6 else 3
        filas = max(1, (cantidad + columnas - 1) // columnas)
        if cantidad != self.cantidad_visible:
            self.cantidad_visible = cantidad
            if cantidad:
                self.vista_vacia.place_forget()
            else:
                self.vista_vacia.place(relwidth=1, relheight=1)
            for columna in range(3):
                activa = columna < columnas
                self.galeria.columnconfigure(columna, weight=int(activa), uniform="resultados" if activa else "")
            for fila in range(4):
                activa = fila < filas
                self.galeria.rowconfigure(fila, weight=int(activa), uniform="resultados" if activa else "")
            for i, (tarjeta, _, _) in enumerate(self.tarjetas):
                if i < cantidad:
                    fila, columna = divmod(i, columnas)
                    tarjeta.grid(row=fila, column=columna, sticky="nsew", padx=3, pady=3)
                else:
                    tarjeta.grid_remove()

        tamano = (
            max(1, self.galeria.winfo_width() // columnas - 6),
            max(1, self.galeria.winfo_height() // filas - 30),
        )
        for i, (ruta, distancia, imagen) in enumerate(resultados):
            _, foto, leyenda = self.tarjetas[i]
            clave = (ruta, tamano)
            if clave != getattr(foto, "clave", None):
                if imagen is None:
                    foto.configure(image="", text="Imagen no disponible")
                    foto.foto = None
                else:
                    self.mostrar_imagen(foto, imagen, tamano)
                foto.clave = clave
            correcta = ruta == self.respuesta_esperada
            cursor = "hand2" if self.ranking_foto else ""
            foto.configure(cursor=cursor)
            leyenda.configure(
                cursor=cursor, style="Correcta.TLabel" if correcta else "TLabel",
                text=f"#{i + 1} · {distancia:.4g}" + (" · Correcta" if correcta else ""),
            )

    def actualizar_cuadro(self, imagen):
        modo_foto = self.modo.get() == "Foto"
        if modo_foto and self.boton_foto.instate(["disabled"]):
            self.boton_foto.state(["!disabled"])
            self.estado_camara.configure(text="Encuadrá la prenda y pulsá Sacar foto.")
        if self.foto_capturada is not None:
            imagen = self.foto_capturada

        porcentaje = int(self.recorte.get())
        x, y, lado = recorte_centrado(imagen, porcentaje)
        vista = (porcentaje, self.vista_camara.winfo_width(), self.vista_camara.winfo_height())
        if imagen is not self.ultimo_fotograma or vista != self.vista_anterior:
            previa = imagen.copy()
            cv2.rectangle(previa, (x, y), (x + lado - 1, y + lado - 1), (75, 230, 155), 2)
            self.mostrar_imagen(self.vista_camara, previa)
            primer_fotograma = self.ultimo_fotograma is None
            self.ultimo_fotograma = imagen
            self.vista_anterior = vista
            if primer_fotograma:
                self.actualizar_botones_alta()

        ahora = perf_counter()
        corresponde_buscar = self.consulta_foto_pendiente if modo_foto else ahora >= self.proxima_consulta
        if self.ocupada or self.alta_pendiente or not corresponde_buscar:
            return
        self.ocupada = True
        self.consulta_foto_pendiente = False
        self.proxima_consulta = ahora + 1 / int(self.frecuencia.get())
        # Una foto conserva incluso los puestos que quedan fuera de la galería.
        top_k = None if modo_foto else self.top_k.get()
        self.trabajos.put_nowait((
            self.revision, self.dataset.get().casefold(), self.descriptor.get().casefold(),
            imagen[y:y + lado, x:x + lado].copy(), top_k,
        ))
        if not self.estado_busqueda.cget("text"):
            self.estado_busqueda.configure(text="Buscando…")

    def actualizar(self):
        try:
            dispositivos, error = self.detecciones.get_nowait()
        except Empty:
            pass
        else:
            self.aplicar_dispositivos(dispositivos, error)

        try:
            revision, resultado, error, base_lista = self.resultados.get_nowait()
        except Empty:
            pass
        else:
            self.ocupada = False
            if revision == self.revision:
                if resultado is not None:
                    self.ultimos_resultados, ms, self.ranking_foto = resultado
                    self.mostrar_resultados()
                    self.mostrar_evaluacion()
                    nombre = self.ultimos_resultados[0][0].name
                    self.estado_busqueda.configure(text=f"Primera: {nombre}\nConsulta: {ms:.0f} ms")
                else:
                    self.estado_busqueda.configure(text=error)
                    self.proxima_consulta = perf_counter() + (2 if base_lista else 10)

        try:
            alta = self.altas.get_nowait()
        except Empty:
            pass
        else:
            self.finalizar_alta(*alta)

        version, imagen, error = self.fotograma
        if self.sesion_camara[1] is not None and version == self.sesion_camara[0]:
            if error:
                self.solicitar_camara(None)
                self.estado_camara.configure(text=error)
            elif imagen is not None:
                self.actualizar_cuadro(imagen)
        self.ventana.after(30, self.actualizar)

    def cerrar(self):
        self.fin.set()
        self.ventana.destroy()


def main():
    ventana = tk.Tk()
    AppCamara(ventana)
    ventana.mainloop()


if __name__ == "__main__":
    main()
