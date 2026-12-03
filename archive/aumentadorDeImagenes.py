import os
import cv2

carpeta = "./archive/images_compressed/"
carpetaAumentadas = "./imagenesAumentadas/"

imagenes = os.listdir(carpeta)

def moverHue(im,angulo):
    imHSV=cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    imHSV[:, :, 0] = (imHSV[:, :, 0] + angulo) % 180
    return cv2.cvtColor(imHSV, cv2.COLOR_HSV2BGR)

def crearMasImagenes():
    if not os.path.exists("./imagenesAumentadas"):
        os.mkdir("imagenesAumentadas/")
    porcentaje=0
    i=0
    for imagen in imagenes:
        im = cv2.imread(carpeta+imagen)
        
        cv2.imwrite(carpetaAumentadas+imagen[0:-4]+"v0.jpg", im)

        im2 = moverHue(im.copy(), 60)
        cv2.imwrite(carpetaAumentadas+imagen[0:-4]+"v1.jpg", im2)
        im3 = moverHue(im.copy(), 120)
        cv2.imwrite(carpetaAumentadas+imagen[0:-4]+"v2.jpg", im3)
        i+=1
        valorPorcentaje=(i/len(imagenes)*100)//1 
        if (valorPorcentaje > porcentaje):
            print(str(valorPorcentaje)+"%")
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

eliminarImagenesVacias()
crearMasImagenes()