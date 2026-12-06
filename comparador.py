import numpy as np

def d1(f1, f2):
    return np.sum(np.abs(f1 - f2) / (1.0 + f1 + f2),axis=1)

def comparador(featureImagen, featureBase, nombresImagenes):
    featureBase.reshape(len(featureBase), -1)
    vec_imagen = featureImagen.ravel().astype(np.float32, copy = False)
    vec_de_base = featureBase.reshape(len(featureBase),-1)
    vec_distancias = np.empty(len(vec_de_base))

    for i in range(0, len(vec_de_base), 1000):
        bloque = vec_de_base[i:i+1000].astype(np.float32, copy = False)
        diferencia = np.abs(bloque - vec_imagen )
        vec_distancias[i:i + 1000] = d1(vec_imagen, bloque)
        indices = np.argsort(vec_distancias)[:10]
        resultados = []
        for i in indices:
            resultados.append((nombresImagenes[i], float(vec_distancias[i])))

        return resultados
