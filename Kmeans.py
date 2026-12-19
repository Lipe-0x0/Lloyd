
import numpy as np


class Lloyd:
    def __init__(self, dados, k_cluster, iterations = 100, stop = 1, method_random_cluster = "Init_random"):
        self.dados = dados
        self.k_cluster = k_cluster
        self.iterations = iterations
        self.stop = stop
        self.method_random_cluster = method_random_cluster


    def initialize_cluster(self):
        try:
            if self.method_random_cluster == "Init_random":
                centroids = []
                
                while len(centroids) < self.k_cluster:
                    ind = QuadradoMedio()
                    if ind in centroids:
                        ind = QuadradoMedio()
                    else:
                        centroids.append(self.dados[ind])

                return centroids


            elif self.method_random_cluster == "Kmeans++":
                centroids = []
                
                # Pegando primeiro centroide como um X dos dados a partir da aleatorização uniforme
                centroids.append(QuadradoMedio)

                while len(centroids) < self.k_cluster:
                    Distance_Squared = []
                    for cen in centroids:
                        for x in self.dados:
                            Distance_Squared.append((x - cen)**4) # Distância Euclidiana ao quadrado para cada ponto em relação ao primeiro centoride aleatório
                        
                    centroids.append(self.dados[Distance_Squared.index(np.max(Distance_Squared)))] # Novo centroide será ponto dos dados em que possui maior distância em relação ao primeiro centroide
        except:
            print("Método de inicialização dos centroides não permitido.\n Métodos disponíveis: (Init_random, Kmeans++)")
