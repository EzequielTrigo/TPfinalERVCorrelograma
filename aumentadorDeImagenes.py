import os
import cv2
from skimage import color
import numpy as np

carpeta = "./archive/images_compressed/"
carpetaAumentadas = "./imagenesAumentadas/"

imagenes = os.listdir(carpeta)
scalarResize = 0.5
def moverHue(imHSV,angulo):
    imHSV[:, :, 0] = (imHSV[:, :, 0] + angulo/360) % 1.0
    imRGB=color.hsv2rgb(imHSV)
    imRGB = (imRGB * 255).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(imRGB, cv2.COLOR_RGB2BGR)

def crearMasImagenes():
    if not os.path.exists("./imagenesAumentadas"):
        os.mkdir("imagenesAumentadas/")
    porcentaje=0
    i=0
    for imagen in imagenes:
        im = cv2.imread(carpeta+imagen)
        im = cv2.resize(im, None, fx=scalarResize, fy=scalarResize, interpolation=cv2.INTER_AREA)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        cv2.imwrite(carpetaAumentadas+imagen[0:-4]+"v0.jpg", im)

        imRGB = color.rgb2hsv(im)
        im2 = moverHue(imRGB.copy(), 120)
        cv2.imwrite(carpetaAumentadas+imagen[0:-4]+"v1.jpg", im2)

        im3 = moverHue(imRGB.copy(), 240)
        cv2.imwrite(carpetaAumentadas+imagen[0:-4]+"v2.jpg", im3)
        
        i+=1
        valorPorcentaje=(i/len(imagenes)*100)//1 
        if (valorPorcentaje > porcentaje):
            print(str(valorPorcentaje)+"%"+", cantImagenesAgregadas: "+str(i*3))
            porcentaje=valorPorcentaje

def eliminarImagenesVacias():
    if not os.path.exists("./imagenesAumentadas"):
        os.mkdir("imagenesAumentadas/")
    i=0
    for imagen in imagenes:
        im = cv2.imread(carpeta+imagen)
        if im is None:
            print("Elimino: " + imagen)
            os.remove(carpeta+imagen)

#eliminarImagenesVacias()
#crearMasImagenes()