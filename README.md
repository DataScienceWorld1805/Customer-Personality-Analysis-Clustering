# Análisis de Clustering - Customer Personality Analysis

Este proyecto realiza un análisis completo de clustering para segmentar clientes basado en su comportamiento de compra y características demográficas. El código está simplificado y optimizado para facilitar su comprensión y uso.


## Características

El script realiza las siguientes tareas:

1. **Carga y exploración de datos**: Analiza la estructura del dataset, identifica valores faltantes y variables constantes
2. **Limpieza de datos**: 
   - **Valores faltantes**: Completa TODAS las variables numéricas con la mediana (método robusto a outliers)
   - **Outliers**: Detecta outliers usando Isolation Forest y los trata con método IQR modificado (capping a percentiles 1 y 99)
   - Elimina variables constantes (sin variación)
   - Transforma fechas a días desde registro
3. **Preprocesamiento**:
   - Codifica variables categóricas (Education, Marital_Status)
   - Estandariza variables numéricas
   - Crea variables derivadas (Total_Spent, Total_Purchases, Total_Children, Total_Campaigns_Accepted)
4. **Búsqueda de clusters óptimos**: Usa método del codo, silhouette score y Davies-Bouldin (mínimo 4 clusters recomendado)
5. **Aplicación de algoritmos**:
   - K-Means
   - Hierarchical Clustering
   - Gaussian Mixture Model
   - Selecciona automáticamente el mejor modelo según Silhouette Score
6. **Visualización**: Gráficos PCA y análisis de características por cluster
7. **Análisis de clusters**: Perfiles detallados de cada segmento con estadísticas
8. **Exportación**: Guarda resultados en CSV con asignación de clusters

## Archivos Generados

- `optimal_clusters.png`: Gráficos para determinar el número óptimo de clusters
- `clusters_visualization.png`: Visualización de clusters en espacio PCA
- `cluster_analysis.png`: Análisis de características por cluster
- `customers_with_clusters.csv`: Dataset con asignación de clusters

## Personalización

Puedes modificar el número de clusters en el script (`customer_clustering.py`, línea 514):

```python
# Para encontrar automáticamente el óptimo (mínimo 4 clusters):
analizador.run_full_analysis(n_clusters=None, max_k=10)

# Para usar un número específico (por defecto usa 5):
analizador.run_full_analysis(n_clusters=5, max_k=10)
```

## Mejoras Implementadas

- **Código simplificado**: Más fácil de leer y entender
- **Tratamiento robusto de outliers**: Isolation Forest + IQR modificado
- **Imputación con mediana**: Para todas las variables numéricas (más robusta que la media)
- **Detección automática del mejor modelo**: Compara 3 algoritmos y selecciona el mejor
- **Mínimo 4 clusters**: Asegura una segmentación útil para marketing

## Resultados Típicos

El análisis genera 5 segmentos de clientes:
- **Cluster 0**: Clientes Básicos (46.7%) - Ingresos bajos, gasto bajo
- **Cluster 1**: Clientes Activos (24.6%) - Ingresos medios, gasto medio
- **Cluster 2**: Clientes Premium (18.4%) - Ingresos altos, gasto alto
- **Cluster 3**: Clientes VIP (9.0%) - Ingresos muy altos, alta aceptación de campañas
- **Cluster 4**: Clientes Champions (1.3%) - Alta aceptación de campañas

