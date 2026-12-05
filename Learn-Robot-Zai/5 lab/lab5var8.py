import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA, TruncatedSVD
import warnings
import os

warnings.filterwarnings('ignore')

print("Загрузка локальных данных...")
file_path = "SMSSpamCollection.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(f"Файл {file_path} не найден! Убедитесь, что он лежит в папке со скриптом.")

try:
    df = pd.read_csv(file_path, sep='\t', header=None, names=['label', 'message'], encoding='latin-1')
    if df.shape[1] != 2 or df['label'].isnull().any():
        raise ValueError
except Exception:
    # Fallback: CSV с колонками v1, v2 (типичный вариант с Kaggle)
    df = pd.read_csv(file_path, encoding='latin-1')
    df = df.iloc[:, :2]
    df.columns = ['label', 'message']

df = df.dropna(subset=['message']).reset_index(drop=True)
print(f"Загружено записей: {len(df)}")
print(f"Распределение меток:\n{df['label'].value_counts()}")
print(f"Пример сообщения: {df['message'].iloc[0][:80]}...")

print("\nВекторизация текста (TF-IDF)...")
vectorizer = TfidfVectorizer(
    max_features=1000,      # ограничим размерность для скорости кластеризации
    stop_words='english',
    min_df=2,
    max_df=0.9,
    ngram_range=(1, 2)
)
X_tfidf = vectorizer.fit_transform(df['message'])
print(f"Размерность после TF-IDF: {X_tfidf.shape}")

# Масштабирование (как в исходном коде)
scaler = StandardScaler(with_mean=False)  # разреженная матрица
X_scaled = scaler.fit_transform(X_tfidf)

# Для метрик и DBSCAN нужна плотная матрица
X_dense = X_scaled.toarray() if hasattr(X_scaled, 'toarray') else X_scaled

print("\n--- K-Means ---")
inertias = []
silhouettes_km = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_dense)
    inertias.append(kmeans.inertia_)
    sil = silhouette_score(X_dense, labels)
    silhouettes_km.append(sil)
    print(f"  k={k}: inertia={kmeans.inertia_:.2f}, silhouette={sil:.4f}")

best_k_km = K_range[np.argmax(silhouettes_km)]
print(f"Лучшее k для K-Means (по силуэту): {best_k_km}")

kmeans_best = KMeans(n_clusters=best_k_km, random_state=42, n_init=10)
labels_km = kmeans_best.fit_predict(X_dense)
sil_km = silhouette_score(X_dense, labels_km)
dbi_km = davies_bouldin_score(X_dense, labels_km)

print("\n--- Agglomerative Clustering ---")
best_agg_score = -1
best_agg_params = {}

# Для текста 'ward' требует евклидову метрику, но работает медленнее — оставим для полноты
for linkage in ['ward', 'average', 'complete']:
    for k in range(2, 11):
        try:
            agg = AgglomerativeClustering(n_clusters=k, linkage=linkage)
            labels = agg.fit_predict(X_dense)
            if len(set(labels)) > 1:
                sil = silhouette_score(X_dense, labels)
                if sil > best_agg_score:
                    best_agg_score = sil
                    best_agg_params = {'linkage': linkage, 'n_clusters': k}
                    print(f"  linkage={linkage}, k={k}: silhouette={sil:.4f} (новый лучший)")
        except Exception:
            pass

print(f"Лучшие параметры Agglomerative: {best_agg_params}")
agg_best = AgglomerativeClustering(**best_agg_params)
labels_agg = agg_best.fit_predict(X_dense)
sil_agg = silhouette_score(X_dense, labels_agg)
dbi_agg = davies_bouldin_score(X_dense, labels_agg)

print("\nDBSCAN")
# Для TF-IDF косинусное расстояние — метрика более осмысленна, чем евклидова
eps_values = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
min_samples_values = [3, 5, 10]

best_db_score = -1
best_db_params = {}

for eps in eps_values:
    for min_samples in min_samples_values:
        db = DBSCAN(eps=eps, min_samples=min_samples, metric='cosine')
        labels = db.fit_predict(X_dense)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)

        if n_clusters > 1 and n_noise < len(labels) * 0.9:
            sil = silhouette_score(X_dense, labels, metric='cosine')
            if sil > best_db_score:
                best_db_score = sil
                best_db_params = {'eps': eps, 'min_samples': min_samples}
                print(f"  eps={eps}, min_samples={min_samples}: clusters={n_clusters}, "
                      f"noise={n_noise}, silhouette={sil:.4f} (новый лучший)")

if best_db_params:
    db_best = DBSCAN(metric='cosine', **best_db_params)
    labels_db = db_best.fit_predict(X_dense)
    sil_db = silhouette_score(X_dense, labels_db, metric='cosine')
    dbi_db = davies_bouldin_score(X_dense, labels_db)
    n_clusters_db = len(set(labels_db)) - (1 if -1 in labels_db else 0)
    n_noise_db = list(labels_db).count(-1)
else:
    print("DBSCAN не нашёл подходящих параметров (все точки — шум или один кластер).")
    labels_db = None
    sil_db = None
    dbi_db = None

print("\n" + "=" * 70)
print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
print("=" * 70)
print(f"{'Алгоритм':<25} {'Silhouette':<15} {'Davies-Bouldin':<15} {'Кластеров':<10}")
print("-" * 70)
print(f"{'K-Means (k=' + str(best_k_km) + ')':<25} {sil_km:<15.4f} {dbi_km:<15.4f} {best_k_km:<10}")
print(f"{'Agglomerative':<25} {sil_agg:<15.4f} {dbi_agg:<15.4f} {best_agg_params['n_clusters']:<10}")
if labels_db is not None:
    print(f"{'DBSCAN':<25} {sil_db:<15.4f} {dbi_db:<15.4f} {n_clusters_db:<10} (шум: {n_noise_db})")
else:
    print(f"{'DBSCAN':<25} {'N/A':<15} {'N/A':<15} {'N/A':<10}")
print("=" * 70)

print("\nПостроение графиков (PCA/TruncatedSVD)...")
# Для разреженных TF-IDF обычно используют TruncatedSVD (LSA),
# но раз данные уже смасштабированы, PCA тоже подходит. Используем PCA для совместимости.
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_dense)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=labels_km, cmap='tab10', s=5, alpha=0.6)
axes[0].set_title(f'K-Means (k={best_k_km})\nSilhouette={sil_km:.3f}')
axes[0].set_xlabel('PC1')
axes[0].set_ylabel('PC2')

axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=labels_agg, cmap='tab10', s=5, alpha=0.6)
axes[1].set_title(
    f'Agglomerative (k={best_agg_params["n_clusters"]}, {best_agg_params["linkage"]})\nSilhouette={sil_agg:.3f}')
axes[1].set_xlabel('PC1')
axes[1].set_ylabel('PC2')

if labels_db is not None:
    axes[2].scatter(X_pca[:, 0], X_pca[:, 1], c=labels_db, cmap='tab10', s=5, alpha=0.6)
    axes[2].set_title(
        f'DBSCAN (eps={best_db_params["eps"]}, min_samples={best_db_params["min_samples"]})\n'
        f'Silhouette={sil_db:.3f}')
else:
    axes[2].text(0.5, 0.5, 'DBSCAN\nне дал результатов', ha='center', va='center', transform=axes[2].transAxes)
axes[2].set_xlabel('PC1')
axes[2].set_ylabel('PC2')

plt.tight_layout()
plt.savefig('clustering_results.png', dpi=150)
plt.show()

fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(list(K_range), inertias, 'bo-')
ax1.set_xlabel('Число кластеров (k)')
ax1.set_ylabel('Inertia')
ax1.set_title('Метод локтя (K-Means)')
ax1.grid(True, alpha=0.3)

ax2.plot(list(K_range), silhouettes_km, 'ro-')
ax2.set_xlabel('Число кластеров (k)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Коэффициент силуэта (K-Means)')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('kmeans_elbow.png', dpi=150)
plt.show()

print("\nСоответствие кластеров K-Means исходным меткам")
df['cluster'] = labels_km
crosstab = pd.crosstab(df['cluster'], df['label'])
print(crosstab)

print("\nГотово. Графики сохранены в файлы 'clustering.png' и 'kmeans.png'.")