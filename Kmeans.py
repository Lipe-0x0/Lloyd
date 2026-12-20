
import numpy as np


class Lloyd:
    def __init__(self, dados, k_cluster, iterations = 100, stop = 1, method_random_cluster = "Init_random"):
        self.dados = dados
        self.k_cluster = k_cluster
        self.iterations = iterations
        self.stop = stop
        self.method_random_cluster = method_random_cluster


    def initialize_cluster(self):
        if self.method_random_cluster == "Init_random":
            centroids = []
                
            while len(centroids) < self.k_cluster:
                cen = self.dados[np.random.integers(0, len(self.dados)]

                if cen in centroids:
                    cen = self.dados[np.random.integers(0, len(self.dados)]
                else:
                    centroids.append(cen)

            return centroids


        elif self.method_random_cluster == "Kmeans++":
            centroids = []
            firstindex = np.random.integers(0, len(self.dados))
                
            # Pegando primeiro centroide como um X dos dados a partir da aleatorização uniforme
            centroids.append(self.dados[firstindex])

            while len(centroids) < self.k_cluster:
                Distance_Squared = []
                # Para cada X devo computar a distância dele em relação ao centroide aleatorio
                for x in self.dados:
                    minDistance =  np.sqrt(np.sum((x - centroids[0])**2)) # Distância Euclidiana ao quadrado para cada ponto em relação ao primeiro centoride aleatório
                    for cen in centroids:
                        d = np.sqrt(np.sum((x - cen)**2))

                        if d < minDistance:
                            Distance_Squared.append(minDistance**2)

                # Escolhendo o próximo centroide a partir da probabilidade proporcional de Distance_Squared
                total = np.sum(Distance_Squared)
                threshold = np.random.uniform(0, total)
                cumulativo = 0
                for i in range(len(self.dados)):
                    cumulativo += Distance_Squared[i]
                    if cumulativo >= threshold:
                        centroids.append(self.dados[i])
                        break
                
            return centroids


    def fit(self):
        for it in self.iterations:
            

