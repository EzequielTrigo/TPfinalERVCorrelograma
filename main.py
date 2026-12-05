from correlograma import crearFeatureBase, crearYguardarFeatureBaseCorrelograma, cargarFeatureBaseCorrelograma, calcularFeatureDeImagenCor
from autocorrelograma import crearFeatureBaseAutocorrelograma, crearYguardarFeatureBaseAutocorrelograma, cargarFeatureBaseAutocorrelograma, calcularFeatureDeImagenAutoCor
from histograma import crearFeatureBaseHistograma, crearYguardarFeatureBaseHistograma, cargarFeatureBaseHistograma, calcularFeatureDeImagenHistograma

def cargarFeatures():
    featureBaseCorrelograma = cargarFeatureBaseCorrelograma()
    featureBaseAutocorrelograma = cargarFeatureBaseAutocorrelograma()
    featureBaseHistograma = cargarFeatureBaseHistograma()
    if featureBaseCorrelograma is None:
        print("Creando featureBaseCorrelograma...")
        crearYguardarFeatureBaseCorrelograma()
        featureBaseCorrelograma = cargarFeatureBaseCorrelograma()
    if featureBaseAutocorrelograma is None:
        print("Creando featureBaseAutocorrelograma...")
        crearYguardarFeatureBaseAutocorrelograma()
        featureBaseAutocorrelograma = cargarFeatureBaseAutocorrelograma()
    if featureBaseHistograma is None:
        print("Creando featureBaseHistograma...")
        crearYguardarFeatureBaseHistograma()
        featureBaseHistograma = cargarFeatureBaseHistograma()
    return featureBaseCorrelograma, featureBaseAutocorrelograma, featureBaseHistograma

def main():

    featureBaseCorrelograma, featureBaseAutocorrelograma, featureBaseHistograma = cargarFeatures()

    

if __name__ == "__main__":
    main()