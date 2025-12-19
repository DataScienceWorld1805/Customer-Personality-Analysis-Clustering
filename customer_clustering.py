"""
Análisis de Clustering para Customer Personality Analysis
Script simplificado para segmentación de clientes mediante clustering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
import warnings
warnings.filterwarnings('ignore')

# Configuración de gráficos
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class CustomerClustering:
    """Clase para realizar clustering de clientes"""
    
    def __init__(self, csv_path):
        """Inicializa con la ruta del archivo CSV"""
        self.csv_path = csv_path
        self.df = None
        self.df_clean = None
        self.scaler = StandardScaler()
        self.encoders = {}
    
    def load_data(self):
        """Carga el dataset desde CSV"""
        print("=" * 60)
        print("CARGANDO DATOS")
        print("=" * 60)
        
        self.df = pd.read_csv(self.csv_path, sep='\t')
        print(f"[OK] Dataset cargado: {self.df.shape[0]} filas, {self.df.shape[1]} columnas")
        return self.df
    
    def explore_data(self):
        """Explora y muestra información básica del dataset"""
        print("\n" + "=" * 60)
        print("EXPLORACIÓN DE DATOS")
        print("=" * 60)
        
        # Información general
        print("\n1. Información del dataset:")
        print(f"   Filas: {self.df.shape[0]}, Columnas: {self.df.shape[1]}")
        
        # Valores faltantes
        print("\n2. Valores faltantes:")
        missing = self.df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) > 0:
            for col, count in missing.items():
                pct = (count / len(self.df)) * 100
                print(f"   {col}: {count} ({pct:.1f}%)")
        else:
            print("   [OK] No hay valores faltantes")
        
        # Variables categóricas
        print("\n3. Variables categóricas:")
        print(f"   Education: {self.df['Education'].unique()}")
        print(f"   Marital_Status: {self.df['Marital_Status'].unique()}")
        
        # Variables constantes (sin variación)
        print("\n4. Variables constantes (a eliminar):")
        constant_cols = []
        for col in self.df.columns:
            if self.df[col].nunique() == 1:
                constant_cols.append(col)
                print(f"   - {col}")
        
        return constant_cols
    
    def clean_data(self, constant_cols):
        """Limpia y prepara los datos para el análisis"""
        print("\n" + "=" * 60)
        print("LIMPIEZA DE DATOS")
        print("=" * 60)
        
        self.df_clean = self.df.copy()
        
        # Paso 1: Eliminar columnas innecesarias
        print("\n1. Eliminando columnas innecesarias...")
        cols_to_drop = constant_cols + ['ID']
        self.df_clean = self.df_clean.drop(columns=cols_to_drop, errors='ignore')
        print(f"   [OK] Eliminadas: {cols_to_drop}")
        
        # Paso 2: Transformar fecha a días desde registro
        print("\n2. Transformando fecha de registro...")
        self.df_clean['Dt_Customer'] = pd.to_datetime(self.df_clean['Dt_Customer'], format='%d-%m-%Y')
        fecha_max = self.df_clean['Dt_Customer'].max()
        self.df_clean['Days_Since_Enrollment'] = (fecha_max - self.df_clean['Dt_Customer']).dt.days
        self.df_clean = self.df_clean.drop(columns=['Dt_Customer'])
        print(f"   [OK] Transformado a días desde {fecha_max.date()}")
        
        # Paso 3: Crear variables nuevas (derivadas)
        print("\n3. Creando variables nuevas...")
        
        # Gasto total en todas las categorías
        gastos = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 
                 'MntSweetProducts', 'MntGoldProds']
        self.df_clean['Total_Spent'] = self.df_clean[gastos].sum(axis=1)
        
        # Total de compras en todos los canales
        compras = ['NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases']
        self.df_clean['Total_Purchases'] = self.df_clean[compras].sum(axis=1)
        
        # Total de hijos
        self.df_clean['Total_Children'] = self.df_clean['Kidhome'] + self.df_clean['Teenhome']
        
        # Total de campañas aceptadas
        campañas = ['AcceptedCmp1', 'AcceptedCmp2', 'AcceptedCmp3', 'AcceptedCmp4', 'AcceptedCmp5']
        self.df_clean['Total_Campaigns_Accepted'] = self.df_clean[campañas].sum(axis=1)
        
        print("   [OK] Variables creadas: Total_Spent, Total_Purchases, Total_Children, Total_Campaigns_Accepted")
        
        # Paso 4: Completar valores faltantes con mediana
        print("\n4. Completando valores faltantes con mediana...")
        numeric_cols = self.df_clean.select_dtypes(include=[np.number]).columns.tolist()
        missing_cols = self.df_clean[numeric_cols].isnull().sum()
        missing_cols = missing_cols[missing_cols > 0]
        
        if len(missing_cols) > 0:
            imputer = SimpleImputer(strategy='median')
            self.df_clean[numeric_cols] = imputer.fit_transform(self.df_clean[numeric_cols])
            print(f"   [OK] Completados valores faltantes en: {list(missing_cols.index)}")
        else:
            print("   [OK] No hay valores faltantes")
        
        # Paso 5: Tratar outliers (valores extremos)
        print("\n5. Tratando outliers...")
        self._treat_outliers()
        
        print(f"\n[OK] Dataset limpio: {self.df_clean.shape[0]} filas, {self.df_clean.shape[1]} columnas")
        return self.df_clean
    
    def _treat_outliers(self):
        """Método auxiliar para tratar outliers"""
        # Variables importantes para detectar outliers
        vars_importantes = ['Income', 'MntWines', 'MntMeatProducts', 'Total_Spent', 
                           'NumWebPurchases', 'NumStorePurchases', 'NumCatalogPurchases',
                           'Total_Purchases', 'Days_Since_Enrollment']
        vars_importantes = [v for v in vars_importantes if v in self.df_clean.columns]
        
        # Detectar outliers con Isolation Forest
        X_outlier = self.df_clean[vars_importantes].copy()
        scaler_robusto = RobustScaler()
        X_outlier_scaled = scaler_robusto.fit_transform(X_outlier)
        
        iso_forest = IsolationForest(contamination=0.05, random_state=42)
        outlier_labels = iso_forest.fit_predict(X_outlier_scaled)
        n_outliers = (outlier_labels == -1).sum()
        print(f"   Detectados {n_outliers} outliers ({n_outliers/len(self.df_clean)*100:.1f}%)")
        
        # Ajustar outliers usando método IQR (capar valores extremos)
        print("   Ajustando valores extremos...")
        for var in vars_importantes:
            Q1 = self.df_clean[var].quantile(0.25)
            Q3 = self.df_clean[var].quantile(0.75)
            IQR = Q3 - Q1
            
            limite_inf = Q1 - 1.5 * IQR
            limite_sup = Q3 + 1.5 * IQR
            
            p1 = self.df_clean[var].quantile(0.01)
            p99 = self.df_clean[var].quantile(0.99)
            
            # Contar outliers
            n_outliers_var = ((self.df_clean[var] < limite_inf) | 
                             (self.df_clean[var] > limite_sup)).sum()
            
            if n_outliers_var > 0:
                # Capar valores extremos
                self.df_clean.loc[self.df_clean[var] < limite_inf, var] = max(p1, limite_inf)
                self.df_clean.loc[self.df_clean[var] > limite_sup, var] = min(p99, limite_sup)
                print(f"     {var}: {n_outliers_var} valores ajustados")
    
    def preprocess_data(self):
        """Prepara los datos para clustering"""
        print("\n" + "=" * 60)
        print("PREPROCESAMIENTO")
        print("=" * 60)
        
        df = self.df_clean.copy()
        
        # Variables categóricas a codificar
        cat_cols = ['Education', 'Marital_Status']
        
        # Codificar variables categóricas a números
        print("\nCodificando variables categóricas...")
        for col in cat_cols:
            encoder = LabelEncoder()
            df[col + '_encoded'] = encoder.fit_transform(df[col].astype(str))
            self.encoders[col] = encoder
            print(f"   [OK] {col} codificado")
        
        # Eliminar columnas categóricas originales
        df = df.drop(columns=cat_cols)
        
        # Seleccionar todas las columnas numéricas (excepto Response)
        clustering_cols = [c for c in df.columns if c != 'Response']
        
        # Crear matriz de características
        X = df[clustering_cols].values
        
        # Estandarizar (normalizar) los datos
        print("\nEstandarizando variables...")
        X_scaled = self.scaler.fit_transform(X)
        print(f"   [OK] Matriz lista: {X_scaled.shape[0]} clientes, {X_scaled.shape[1]} características")
        
        return X_scaled, df, clustering_cols
    
    def find_optimal_clusters(self, X_scaled, max_k=10):
        """Encuentra el número óptimo de clusters"""
        print("\n" + "=" * 60)
        print("BÚSQUEDA DEL NÚMERO ÓPTIMO DE CLUSTERS")
        print("=" * 60)
        
        inertias = []
        sil_scores = []
        db_scores = []
        k_range = range(2, max_k + 1)
        
        print("\nProbando diferentes números de clusters...")
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_scaled)
            
            inertias.append(kmeans.inertia_)
            sil_scores.append(silhouette_score(X_scaled, labels))
            db_scores.append(davies_bouldin_score(X_scaled, labels))
            
            print(f"   K={k}: Silhouette={sil_scores[-1]:.3f}, DB={db_scores[-1]:.3f}")
        
        # Crear gráficos
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        axes[0].plot(k_range, inertias, 'bo-')
        axes[0].set_xlabel('Número de Clusters (k)')
        axes[0].set_ylabel('Inercia')
        axes[0].set_title('Método del Codo')
        axes[0].grid(True)
        
        axes[1].plot(k_range, sil_scores, 'ro-')
        axes[1].set_xlabel('Número de Clusters (k)')
        axes[1].set_ylabel('Silhouette Score')
        axes[1].set_title('Silhouette Score (mayor es mejor)')
        axes[1].grid(True)
        
        axes[2].plot(k_range, db_scores, 'go-')
        axes[2].set_xlabel('Número de Clusters (k)')
        axes[2].set_ylabel('Davies-Bouldin Score')
        axes[2].set_title('Davies-Bouldin Score (menor es mejor)')
        axes[2].grid(True)
        
        plt.tight_layout()
        plt.savefig('optimal_clusters.png', dpi=300, bbox_inches='tight')
        print("\n[OK] Gráfico guardado: optimal_clusters.png")
        
        # Encontrar k óptimo
        k_opt_sil = k_range[np.argmax(sil_scores)]
        k_opt_db = k_range[np.argmin(db_scores)]
        
        print(f"\n[OK] K óptimo según Silhouette: {k_opt_sil}")
        print(f"[OK] K óptimo según Davies-Bouldin: {k_opt_db}")
        
        return k_opt_sil, inertias, sil_scores, db_scores
    
    def apply_clustering(self, X_scaled, n_clusters=4):
        """Aplica diferentes algoritmos de clustering"""
        print("\n" + "=" * 60)
        print(f"APLICANDO CLUSTERING (k={n_clusters})")
        print("=" * 60)
        
        results = {}
        
        # K-Means
        print("\n1. K-Means...")
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels_kmeans = kmeans.fit_predict(X_scaled)
        score_kmeans = silhouette_score(X_scaled, labels_kmeans)
        print(f"   [OK] Silhouette: {score_kmeans:.3f}")
        results['KMeans'] = {'labels': labels_kmeans, 'model': kmeans, 'silhouette': score_kmeans}
        
        # Hierarchical
        print("\n2. Hierarchical Clustering...")
        hierarchical = AgglomerativeClustering(n_clusters=n_clusters)
        labels_hier = hierarchical.fit_predict(X_scaled)
        score_hier = silhouette_score(X_scaled, labels_hier)
        print(f"   [OK] Silhouette: {score_hier:.3f}")
        results['Hierarchical'] = {'labels': labels_hier, 'model': hierarchical, 'silhouette': score_hier}
        
        # Gaussian Mixture
        print("\n3. Gaussian Mixture Model...")
        gmm = GaussianMixture(n_components=n_clusters, random_state=42)
        labels_gmm = gmm.fit_predict(X_scaled)
        score_gmm = silhouette_score(X_scaled, labels_gmm)
        print(f"   [OK] Silhouette: {score_gmm:.3f}")
        results['GMM'] = {'labels': labels_gmm, 'model': gmm, 'silhouette': score_gmm}
        
        # Seleccionar el mejor
        mejor = max(results.items(), key=lambda x: x[1]['silhouette'])
        print(f"\n[OK] Mejor modelo: {mejor[0]} (Silhouette: {mejor[1]['silhouette']:.3f})")
        
        return results, mejor
    
    def visualize_clusters(self, X_scaled, results, df_clustering, clustering_cols):
        """Visualiza los clusters usando PCA"""
        print("\n" + "=" * 60)
        print("VISUALIZACIÓN DE CLUSTERS")
        print("=" * 60)
        
        # Reducir a 2 dimensiones con PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        var_pc1 = pca.explained_variance_ratio_[0]
        var_pc2 = pca.explained_variance_ratio_[1]
        print(f"\nVarianza explicada: PC1={var_pc1:.1%}, PC2={var_pc2:.1%}, Total={var_pc1+var_pc2:.1%}")
        
        # Crear gráficos
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, (nombre, resultado) in enumerate(results.items()):
            labels = resultado['labels']
            ax = axes[idx]
            
            scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', 
                               alpha=0.6, s=50)
            ax.set_xlabel(f'PC1 ({var_pc1:.1%})')
            ax.set_ylabel(f'PC2 ({var_pc2:.1%})')
            ax.set_title(f'{nombre}\n(Silhouette: {resultado["silhouette"]:.3f})')
            plt.colorbar(scatter, ax=ax)
        
        plt.tight_layout()
        plt.savefig('clusters_visualization.png', dpi=300, bbox_inches='tight')
        print("\n[OK] Gráfico guardado: clusters_visualization.png")
        
        return X_pca, pca
    
    def analyze_clusters(self, df_clustering, labels, clustering_cols):
        """Analiza las características de cada cluster"""
        print("\n" + "=" * 60)
        print("ANÁLISIS DE CLUSTERS")
        print("=" * 60)
        
        df = df_clustering.copy()
        df['Cluster'] = labels
        n_clusters = len(np.unique(labels))
        
        # Variables importantes para analizar
        vars_clave = ['Income', 'Total_Spent', 'Total_Purchases', 'Recency', 
                     'Total_Children', 'Total_Campaigns_Accepted', 'NumWebVisitsMonth']
        
        # Estadísticas por cluster
        print("\nEstadísticas por cluster:")
        stats = df.groupby('Cluster')[vars_clave].agg(['mean', 'std'])
        print(stats)
        
        # Tamaño de cada cluster
        print("\nTamaño de clusters:")
        sizes = df['Cluster'].value_counts().sort_index()
        for cluster, size in sizes.items():
            pct = (size / len(df)) * 100
            print(f"   Cluster {cluster}: {size} clientes ({pct:.1f}%)")
        
        # Crear gráficos de análisis
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Gráfico 1: Income vs Total_Spent
        for cluster in range(n_clusters):
            datos_cluster = df[df['Cluster'] == cluster]
            axes[0, 0].scatter(datos_cluster['Income'], datos_cluster['Total_Spent'], 
                             label=f'Cluster {cluster}', alpha=0.6, s=50)
        axes[0, 0].set_xlabel('Income')
        axes[0, 0].set_ylabel('Total Spent')
        axes[0, 0].set_title('Income vs Total Spent por Cluster')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Gráfico 2: Distribución de Total_Spent
        for cluster in range(n_clusters):
            datos_cluster = df[df['Cluster'] == cluster]
            axes[0, 1].hist(datos_cluster['Total_Spent'], alpha=0.5, 
                           label=f'Cluster {cluster}', bins=30)
        axes[0, 1].set_xlabel('Total Spent')
        axes[0, 1].set_ylabel('Frecuencia')
        axes[0, 1].set_title('Distribución de Total Spent por Cluster')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Gráfico 3: Recency promedio
        recency_prom = df.groupby('Cluster')['Recency'].mean()
        axes[1, 0].bar(recency_prom.index, recency_prom.values, color='skyblue')
        axes[1, 0].set_xlabel('Cluster')
        axes[1, 0].set_ylabel('Recency Promedio')
        axes[1, 0].set_title('Recency Promedio por Cluster')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Gráfico 4: Total Purchases promedio
        purchases_prom = df.groupby('Cluster')['Total_Purchases'].mean()
        axes[1, 1].bar(purchases_prom.index, purchases_prom.values, color='lightcoral')
        axes[1, 1].set_xlabel('Cluster')
        axes[1, 1].set_ylabel('Total Purchases Promedio')
        axes[1, 1].set_title('Total Purchases Promedio por Cluster')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('cluster_analysis.png', dpi=300, bbox_inches='tight')
        print("\n[OK] Gráfico guardado: cluster_analysis.png")
        
        # Perfiles detallados de cada cluster
        print("\n" + "=" * 60)
        print("PERFILES DE CLUSTERS")
        print("=" * 60)
        
        for cluster in range(n_clusters):
            datos_cluster = df[df['Cluster'] == cluster]
            n_clientes = len(datos_cluster)
            pct = (n_clientes / len(df)) * 100
            
            print(f"\n--- CLUSTER {cluster} ({n_clientes} clientes, {pct:.1f}%) ---")
            print(f"   Income promedio: ${datos_cluster['Income'].mean():,.2f}")
            print(f"   Gasto total promedio: ${datos_cluster['Total_Spent'].mean():,.2f}")
            print(f"   Compras totales promedio: {datos_cluster['Total_Purchases'].mean():.2f}")
            print(f"   Recencia promedio: {datos_cluster['Recency'].mean():.1f} días")
            print(f"   Hijos promedio: {datos_cluster['Total_Children'].mean():.2f}")
            print(f"   Campañas aceptadas promedio: {datos_cluster['Total_Campaigns_Accepted'].mean():.2f}")
        
        return df
    
    def save_results(self, df_analysis):
        """Guarda los resultados en CSV"""
        print("\n" + "=" * 60)
        print("GUARDANDO RESULTADOS")
        print("=" * 60)
        
        archivo = 'customers_with_clusters.csv'
        df_analysis.to_csv(archivo, index=False)
        print(f"[OK] Resultados guardados en: {archivo}")
        return archivo
    
    def run_full_analysis(self, n_clusters=None, max_k=10):
        """Ejecuta el análisis completo paso a paso"""
        print("\n" + "=" * 80)
        print("ANÁLISIS COMPLETO DE CLUSTERING DE CLIENTES")
        print("=" * 80)
        
        # Paso 1: Cargar datos
        self.load_data()
        
        # Paso 2: Explorar datos
        constant_cols = self.explore_data()
        
        # Paso 3: Limpiar datos
        self.clean_data(constant_cols)
        
        # Paso 4: Preprocesar
        X_scaled, df_clustering, clustering_cols = self.preprocess_data()
        
        # Paso 5: Encontrar número óptimo de clusters
        if n_clusters is None:
            optimal_k, _, _, _ = self.find_optimal_clusters(X_scaled, max_k)
            n_clusters = max(optimal_k, 4)  # Mínimo 4 clusters
            print(f"\n[OK] Usando {n_clusters} clusters (óptimo: {optimal_k})")
        else:
            print(f"\n[OK] Usando {n_clusters} clusters (especificado)")
        
        # Paso 6: Aplicar clustering
        results, best_model = self.apply_clustering(X_scaled, n_clusters)
        
        # Paso 7: Visualizar
        X_pca, pca = self.visualize_clusters(X_scaled, results, df_clustering, clustering_cols)
        
        # Paso 8: Analizar clusters
        best_labels = best_model[1]['labels']
        df_analysis = self.analyze_clusters(df_clustering, best_labels, clustering_cols)
        
        # Paso 9: Guardar resultados
        output_file = self.save_results(df_analysis)
        
        # Resumen final
        print("\n" + "=" * 80)
        print("ANÁLISIS COMPLETADO EXITOSAMENTE")
        print("=" * 80)
        print(f"\nArchivos generados:")
        print(f"  [OK] optimal_clusters.png")
        print(f"  [OK] clusters_visualization.png")
        print(f"  [OK] cluster_analysis.png")
        print(f"  [OK] {output_file}")
        
        return df_analysis, results, best_model


# Ejecutar el análisis
if __name__ == "__main__":
    # Configuración
    archivo_csv = 'marketing_campaign.csv'
    
    # Crear analizador
    analizador = CustomerClustering(archivo_csv)
    
    # Ejecutar análisis completo
    # n_clusters=None: encuentra el óptimo automáticamente
    # n_clusters=5: usa 5 clusters específicamente
    resultados, clustering_results, mejor_modelo = analizador.run_full_analysis(n_clusters=5, max_k=10)
