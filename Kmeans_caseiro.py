
import numpy as np


class Kmeans:
    def __init__(self, dados, k_cluster, iterations = 100, min_stop = np.exp(-10), method_random_cluster = "Init_random"):
        self.dados = dados
        self.k_cluster = k_cluster
        self.iterations = iterations
        self.min_stop = min_stop
        self.method_random_cluster = method_random_cluster
        self.centroids_ant = np.array([])
        self.centroids_post = np.array([])
        self.dados_agrupados = ""

    def initialize_cluster(self):
        # Zerando self.centroids caso ele já possua valores dentro
        if len(self.centroids_ant) > 0:
            self.centroids_ant = np.array([])
            self.centroids_post = np.array([])
        
        # Método padrão de inicialização aleatória (pega valores quaisquer dentro conjunto de pontos)
        if self.method_random_cluster == "Init_random":

            self.centroids_ant = np.random.choice(self.dados, self.k_cluster, replace = False)
            self.centroids_post = self.centroids_ant


        # Método Kmeans++
        elif self.method_random_cluster == "Kmeans++":
            firstindex = np.random.randint(0, len(self.dados))
                
            # Pegando primeiro centroide como um X dos dados a partir da aleatorização uniforme
            self.centroids_ant = np.append(self.centroids_ant, self.dados[firstindex])
            self.centroids_post = np.append(self.centroids_post, self.dados[firstindex])

            while len(self.centroids_ant) < self.k_cluster:
                Distance_Squared = np.array([])
                # Para cada X devo computar a distância dele em relação ao centroide aleatorio
                for x in self.dados:
                    minDistance =  (x - self.centroids_ant[0])**2 # Distância Euclidiana ao quadrado para cada ponto em relação ao primeiro centoride aleatório
                    for cen in self.centroids_ant:
                        d = (x - cen)**2
                        if d < minDistance:
                            minDistance = d        
                    Distance_Squared = np.append(Distance_Squared, minDistance)

                # Escolhendo o próximo centroide a partir da probabilidade proporcional de Distance_Squared
                total = np.sum(Distance_Squared)
                threshold = np.random.uniform(0, total)
                cumulativo = 0
                for i in range(len(self.dados)):
                    cumulativo += Distance_Squared[i]
                    if cumulativo >= threshold:
                        self.centroids_ant = np.append(self.centroids_ant, self.dados[i])
                        self.centroids_post = np.append(self.centroids_post, self.dados[i])
                        break


    def fit(self):
        self.initialize_cluster() # Inicializando centroids

        for it in range(self.iterations):
                    
            # Atribuição dos dados em cada cluster
            self.dados_agrupados = np.full((len(self.dados), self.k_cluster), np.nan) # Array de tamanho N x k_cluster, onde armazenará os valores agrupados dos clusters

            for pos, x in enumerate(self.dados):
                Dist_min_index = np.argmin((np.array([x]) - self.centroids_post)**2) # Retorna índice em que X - Centroide é a menor distância
                self.dados_agrupados[pos][Dist_min_index] = x

            # Alterar valores de cada cluster
            for k in range(self.k_cluster):
                for linha in range(self.dados_agrupados.shape[0]):
                    if self.dados_agrupados[linha][k] == 0:
                        self.dados_agrupados[linha][k] = np.nan

            # Atualização dos centroids
            self.centroids_ant = self.centroids_post
            self.centroids_post = np.nanmean(self.dados_agrupados, axis = 0)
                            
            # Função objetivo para J*{t+1} e J*{t}, afim de bater com o critério de parada: |J{t+1} - J{t}| < min_stop 
            J_t = 0
            J_t1 = 0

            for k in range(self.k_cluster):
                for linha in range(self.dados_agrupados.shape[0]):
                    J_t += np.nansum((self.dados_agrupados[linha][k] - self.centroids_ant[k])**2)
                    J_t1 += np.nansum((self.dados_agrupados[linha][k] - self.centroids_post[k])**2)
            
            if np.sqrt((J_t1 - J_t)**2) <= self.min_stop:
                break
        
        return self.centroids_post, self.dados_agrupados
                

            

