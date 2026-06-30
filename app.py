import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


# =========================================================
# 1. LOAD MODEL
# =========================================================

classification_model = joblib.load(
    "model_wine_quality/random_forest_classifier.joblib"
)

regression_model = joblib.load(
    "model_wine_quality/linear_regression_pipeline.joblib"
)

kmeans_model = joblib.load(
    "model_wine_quality/kmeans_model.joblib"
)

cluster_scaler = joblib.load(
    "model_wine_quality/cluster_scaler.joblib"
)

lower_bound = joblib.load(
    "model_wine_quality/iqr_lower_bound.joblib"
)

upper_bound = joblib.load(
    "model_wine_quality/iqr_upper_bound.joblib"
)


# =========================================================
# 2. DAFTAR FITUR
# =========================================================

features = [
    "fixed.acidity",
    "volatile.acidity",
    "citric.acid",
    "residual.sugar",
    "chlorides",
    "free.sulfur.dioxide",
    "total.sulfur.dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

cluster_features = [
    "alcohol",
    "volatile.acidity",
    "sulphates",
    "citric.acid",
    "density",
]


def get_final_estimator(model):
    """Mengambil estimator terakhir jika model disimpan sebagai Pipeline."""
    if hasattr(model, "named_steps"):
        return list(model.named_steps.values())[-1]
    return model


rf_estimator = get_final_estimator(classification_model)
reg_estimator = get_final_estimator(regression_model)


# =========================================================
# 3. JUDUL APLIKASI
# =========================================================

st.set_page_config(
    page_title="Dashboard Prediksi Kualitas Wine",
    page_icon="🍷",
    layout="wide",
)

st.title("🍷 Wine Quality Prediction App")

st.write(
    "Masukkan karakteristik fisik dan kimia wine untuk "
    "memprediksi nilai quality, kategori kualitas, dan cluster "
    "secara bertahap."
)

st.info(
    "Kategori Rendah: quality ≤ 5 | "
    "Kategori Baik: quality ≥ 6"
)


# =========================================================
# 4. LOAD DAN SIAPKAN DATASET UNTUK EVALUASI
# =========================================================

st.markdown("---")
st.subheader("Evaluasi Model")

data = pd.read_csv("wineQualityReds.csv")
data.columns = data.columns.astype(str).str.strip()

# Menghapus kolom indeks tambahan seperti Unnamed: 0 jika ada.
unnamed_columns = [
    column for column in data.columns
    if column.lower().startswith("unnamed")
]

data = data.drop(
    columns=unnamed_columns,
    errors="ignore",
)

required_columns = features + ["quality"]
missing_columns = [
    column for column in required_columns
    if column not in data.columns
]

if missing_columns:
    st.error(
        "Kolom dataset tidak lengkap. Kolom yang belum ditemukan: "
        + ", ".join(missing_columns)
    )
    st.stop()

# Sama dengan data preparation pada notebook: hapus duplikat,
# lalu lakukan IQR clipping tanpa mengurangi jumlah baris lagi.
data = data.drop_duplicates().reset_index(drop=True)

data["quality_category"] = np.where(
    data["quality"] >= 6,
    1,
    0,
)

X = data[features].copy()

X = X.clip(
    lower=lower_bound[features],
    upper=upper_bound[features],
    axis=1,
)

y_classification = data["quality_category"]
y_regression = data["quality"]


# =========================================================
# 5. EVALUASI K-MEANS CLUSTERING
# =========================================================

X_cluster = X[cluster_features].copy()
X_cluster_scaled = cluster_scaler.transform(X_cluster)

cluster_labels = kmeans_model.predict(
    X_cluster_scaled
)

cluster_silhouette = silhouette_score(
    X_cluster_scaled,
    cluster_labels,
)

cluster_db = davies_bouldin_score(
    X_cluster_scaled,
    cluster_labels,
)

cluster_ch = calinski_harabasz_score(
    X_cluster_scaled,
    cluster_labels,
)

cluster_data = X_cluster.copy()
cluster_data["cluster"] = cluster_labels
cluster_data["cluster_display"] = cluster_labels + 1


# =========================================================
# 6. EVALUASI RANDOM FOREST
# =========================================================

_, X_test_cls, _, y_test_cls = train_test_split(
    X,
    y_classification,
    test_size=0.20,
    random_state=42,
    stratify=y_classification,
)

y_pred_cls = classification_model.predict(
    X_test_cls
)

y_prob_cls = classification_model.predict_proba(
    X_test_cls
)[:, 1]

acc = accuracy_score(
    y_test_cls,
    y_pred_cls,
)

prec = precision_score(
    y_test_cls,
    y_pred_cls,
    zero_division=0,
)

rec = recall_score(
    y_test_cls,
    y_pred_cls,
    zero_division=0,
)

f1 = f1_score(
    y_test_cls,
    y_pred_cls,
    zero_division=0,
)

fpr, tpr, _ = roc_curve(
    y_test_cls,
    y_prob_cls,
)

roc_auc = auc(
    fpr,
    tpr,
)


# =========================================================
# 7. EVALUASI LINEAR REGRESSION
# =========================================================

_, X_test_reg, _, y_test_reg = train_test_split(
    X,
    y_regression,
    test_size=0.20,
    random_state=42,
    stratify=y_regression,
)

y_pred_reg = regression_model.predict(
    X_test_reg
)

mae = mean_absolute_error(
    y_test_reg,
    y_pred_reg,
)

mse = mean_squared_error(
    y_test_reg,
    y_pred_reg,
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test_reg,
    y_pred_reg,
)


# =========================================================
# 8. TAMPILKAN EVALUASI
# =========================================================

st.write("### K-Means Clustering")

km_col1, km_col2, km_col3 = st.columns(3)

with km_col1:
    st.info(
        f"Silhouette Score: **{cluster_silhouette:.4f}**"
    )

with km_col2:
    st.warning(
        f"Davies-Bouldin Index: **{cluster_db:.4f}**"
    )

with km_col3:
    st.success(
        f"Calinski-Harabasz Score: **{cluster_ch:.4f}**"
    )

st.write("### Random Forest Classification")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.success(
        f"Accuracy: **{acc:.2f}**"
    )

with col2:
    st.info(
        f"Precision: **{prec:.2f}**"
    )

with col3:
    st.warning(
        f"Recall: **{rec:.2f}**"
    )

with col4:
    st.error(
        f"F1-Score: **{f1:.2f}**"
    )

with col5:
    st.success(
        f"ROC-AUC: **{roc_auc:.2f}**"
    )

st.write("### Linear Regression")

reg_col1, reg_col2, reg_col3, reg_col4 = st.columns(4)

with reg_col1:
    st.info(
        f"MAE: **{mae:.2f}**"
    )

with reg_col2:
    st.warning(
        f"MSE: **{mse:.2f}**"
    )

with reg_col3:
    st.warning(
        f"RMSE: **{rmse:.2f}**"
    )

with reg_col4:
    st.success(
        f"R² Score: **{r2:.2f}**"
    )


# =========================================================
# 9. PILIHAN GRAFIK
# =========================================================

plot_option = st.selectbox(
    "Pilih grafik untuk ditampilkan:",
    [
        "Pilih",
        "Korelasi Pearson",
        "Top 10 Korelasi terhadap Quality",
        "Elbow Method",
        "Silhouette Score",
        "Distribusi Cluster",
        "Visualisasi PCA Cluster",
        "Heatmap Profiling Cluster",
        "Actual vs Predicted",
        "Distribusi Residual",
        "Koefisien Linear Regression",
        "Confusion Matrix",
        "ROC AUC Curve",
        "Feature Importance Random Forest",
    ],
)


# Korelasi Pearson
if plot_option == "Korelasi Pearson":
    st.subheader("Korelasi Pearson Antarvariabel")

    data_korelasi = data[features + ["quality"]]
    corr_pearson = data_korelasi.corr(method="pearson")

    fig, ax = plt.subplots(figsize=(14, 9))

    sns.heatmap(
        corr_pearson,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=0.5,
        vmin=-1,
        vmax=1,
        ax=ax,
    )

    ax.set_title("Korelasi Pearson Antarvariabel")

    st.pyplot(fig)
    plt.close(fig)


# Top 10 korelasi dengan quality
elif plot_option == "Top 10 Korelasi terhadap Quality":
    st.subheader("Top 10 Korelasi terhadap Quality")

    data_korelasi = data[features + ["quality"]]
    corr_pearson = data_korelasi.corr(method="pearson")

    top_corr = (
        corr_pearson["quality"]
        .drop("quality")
        .sort_values(key=abs, ascending=False)
        .head(10)
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    top_corr.plot(
        kind="barh",
        ax=ax,
    )

    ax.axvline(
        0,
        linewidth=1,
    )

    ax.set_title("Top 10 Korelasi terhadap Quality")
    ax.set_xlabel("Nilai Korelasi Pearson")
    ax.set_ylabel("Fitur")

    st.pyplot(fig)
    plt.close(fig)


# Elbow Method
elif plot_option == "Elbow Method":
    st.subheader("Elbow Method")

    inertia_values = []
    k_values = range(2, 11)

    for k in k_values:
        model_k = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=20,
        )

        model_k.fit(X_cluster_scaled)
        inertia_values.append(model_k.inertia_)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        list(k_values),
        inertia_values,
        marker="o",
    )

    ax.set_title("Elbow Method")
    ax.set_xlabel("Jumlah Cluster (k)")
    ax.set_ylabel("Inertia")
    ax.set_xticks(list(k_values))

    st.pyplot(fig)
    plt.close(fig)


# Silhouette Score
elif plot_option == "Silhouette Score":
    st.subheader("Silhouette Score")

    silhouette_scores = []
    k_values = range(2, 11)

    for k in k_values:
        model_k = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=20,
        )

        labels_k = model_k.fit_predict(
            X_cluster_scaled
        )

        score = silhouette_score(
            X_cluster_scaled,
            labels_k,
        )

        silhouette_scores.append(score)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        list(k_values),
        silhouette_scores,
        marker="o",
    )

    ax.set_title("Silhouette Score")
    ax.set_xlabel("Jumlah Cluster (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(list(k_values))

    st.pyplot(fig)
    plt.close(fig)


# Distribusi Cluster
elif plot_option == "Distribusi Cluster":
    st.subheader("Distribusi Cluster")

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.countplot(
        data=cluster_data,
        x="cluster_display",
        ax=ax,
    )

    ax.set_title("Distribusi Data Setiap Cluster")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Jumlah Data")

    for container in ax.containers:
        ax.bar_label(container)

    st.pyplot(fig)
    plt.close(fig)


# Visualisasi PCA
elif plot_option == "Visualisasi PCA Cluster":
    st.subheader("Visualisasi Cluster dengan PCA")

    pca = PCA(n_components=2)

    pca_result = pca.fit_transform(
        X_cluster_scaled
    )

    pca_df = pd.DataFrame({
        "PC1": pca_result[:, 0],
        "PC2": pca_result[:, 1],
        "Cluster": (cluster_labels + 1).astype(str),
    })

    fig, ax = plt.subplots(figsize=(9, 6))

    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="Set2",
        alpha=0.75,
        ax=ax,
    )

    ax.set_title(
        "Visualisasi K-Means Clustering Menggunakan PCA"
    )

    st.pyplot(fig)
    plt.close(fig)


# Heatmap Profiling Cluster
elif plot_option == "Heatmap Profiling Cluster":
    st.subheader("Heatmap Profiling Cluster")

    cluster_profile = cluster_data.groupby(
        "cluster_display"
    )[cluster_features].mean()

    fig, ax = plt.subplots(figsize=(11, 5))

    sns.heatmap(
        cluster_profile,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        ax=ax,
    )

    ax.set_title(
        "Rata-Rata Karakteristik Setiap Cluster"
    )
    ax.set_xlabel("Fitur")
    ax.set_ylabel("Cluster")

    st.pyplot(fig)
    plt.close(fig)


# Actual vs Predicted
elif plot_option == "Actual vs Predicted":
    st.subheader("Nilai Aktual vs Prediksi")

    fig, ax = plt.subplots(figsize=(7, 6))

    sns.scatterplot(
        x=y_test_reg,
        y=y_pred_reg,
        alpha=0.7,
        ax=ax,
    )

    minimum = min(
        y_test_reg.min(),
        y_pred_reg.min(),
    )

    maximum = max(
        y_test_reg.max(),
        y_pred_reg.max(),
    )

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
    )

    ax.set_title("Nilai Quality Aktual vs Prediksi")
    ax.set_xlabel("Quality Aktual")
    ax.set_ylabel("Quality Prediksi")

    st.pyplot(fig)
    plt.close(fig)


# Distribusi Residual
elif plot_option == "Distribusi Residual":
    st.subheader("Distribusi Residual")

    residual = y_test_reg - y_pred_reg

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(
        residual,
        bins=20,
        kde=True,
        ax=ax,
    )

    ax.axvline(
        0,
        linestyle="--",
    )

    ax.set_title(
        "Distribusi Residual Linear Regression"
    )
    ax.set_xlabel("Residual (Aktual - Prediksi)")
    ax.set_ylabel("Frekuensi")

    st.pyplot(fig)
    plt.close(fig)


# Koefisien Linear Regression
elif plot_option == "Koefisien Linear Regression":
    st.subheader("Koefisien Linear Regression")

    if not hasattr(reg_estimator, "coef_"):
        st.warning(
            "Koefisien tidak tersedia pada model regresi yang dimuat."
        )
    else:
        reg_coefficients = pd.Series(
            reg_estimator.coef_,
            index=features,
        ).sort_values()

        fig, ax = plt.subplots(figsize=(9, 6))

        ax.barh(
            reg_coefficients.index,
            reg_coefficients.values,
        )

        ax.set_title(
            "Koefisien Linear Regression"
        )
        ax.set_xlabel("Koefisien")
        ax.set_ylabel("Fitur")

        st.pyplot(fig)
        plt.close(fig)


# Confusion Matrix
elif plot_option == "Confusion Matrix":
    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test_cls,
        y_pred_cls,
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Rendah", "Baik"],
        yticklabels=["Rendah", "Baik"],
        ax=ax,
    )

    ax.set_title(
        "Confusion Matrix Random Forest"
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")

    st.pyplot(fig)
    plt.close(fig)


# ROC AUC Curve
elif plot_option == "ROC AUC Curve":
    st.subheader("ROC AUC Curve")

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        fpr,
        tpr,
        label=f"AUC = {roc_auc:.2f}",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
    )

    ax.set_title(
        "ROC Curve Random Forest Classifier"
    )
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)


# Feature Importance Random Forest
elif plot_option == "Feature Importance Random Forest":
    st.subheader(
        "Feature Importance Random Forest"
    )

    if not hasattr(rf_estimator, "feature_importances_"):
        st.warning(
            "Feature importance tidak tersedia pada model klasifikasi yang dimuat."
        )
    else:
        feature_importance = pd.Series(
            rf_estimator.feature_importances_,
            index=features,
        ).sort_values()

        fig, ax = plt.subplots(figsize=(9, 6))

        ax.barh(
            feature_importance.index,
            feature_importance.values,
        )

        ax.set_title(
            "Feature Importance Random Forest"
        )
        ax.set_xlabel("Importance")
        ax.set_ylabel("Fitur")

        st.pyplot(fig)
        plt.close(fig)


# =========================================================
# 10. SESSION STATE
# =========================================================

if "input_wine" not in st.session_state:
    st.session_state.input_wine = None

if "hasil_quality" not in st.session_state:
    st.session_state.hasil_quality = None

if "hasil_kategori" not in st.session_state:
    st.session_state.hasil_kategori = None

if "hasil_cluster" not in st.session_state:
    st.session_state.hasil_cluster = None


# =========================================================
# 11. INPUT DATA WINE
# =========================================================

st.markdown("---")
st.subheader("Input Data Wine")

st.write(
    "Isi data berikut, kemudian jalankan prediksi "
    "secara berurutan."
)

input_col1, input_col2, input_col3 = st.columns(3)

with input_col1:
    fixed_acidity = st.number_input(
        "Fixed Acidity",
        min_value=0.0,
        value=7.4,
        step=0.1,
    )

    volatile_acidity = st.number_input(
        "Volatile Acidity",
        min_value=0.0,
        value=0.70,
        step=0.01,
    )

    citric_acid = st.number_input(
        "Citric Acid",
        min_value=0.0,
        value=0.00,
        step=0.01,
    )

    residual_sugar = st.number_input(
        "Residual Sugar",
        min_value=0.0,
        value=1.90,
        step=0.1,
    )

with input_col2:
    chlorides = st.number_input(
        "Chlorides",
        min_value=0.0,
        value=0.076,
        step=0.001,
        format="%.3f",
    )

    free_sulfur_dioxide = st.number_input(
        "Free Sulfur Dioxide",
        min_value=0.0,
        value=11.0,
        step=1.0,
    )

    total_sulfur_dioxide = st.number_input(
        "Total Sulfur Dioxide",
        min_value=0.0,
        value=34.0,
        step=1.0,
    )

    density = st.number_input(
        "Density",
        min_value=0.0,
        value=0.99780,
        step=0.00001,
        format="%.5f",
    )

with input_col3:
    ph = st.number_input(
        "pH",
        min_value=0.0,
        max_value=14.0,
        value=3.51,
        step=0.01,
    )

    sulphates = st.number_input(
        "Sulphates",
        min_value=0.0,
        value=0.56,
        step=0.01,
    )

    alcohol = st.number_input(
        "Alcohol",
        min_value=0.0,
        value=9.4,
        step=0.1,
    )


# =========================================================
# 12. TAHAP 1 - PREDIKSI NILAI QUALITY
# =========================================================

st.markdown("---")
st.subheader("Tahap 1 - Prediksi Nilai Quality")

tombol_quality = st.button(
    "1. Prediksi Nilai Quality",
    use_container_width=True,
)

if tombol_quality:
    input_df = pd.DataFrame([{
        "fixed.acidity": fixed_acidity,
        "volatile.acidity": volatile_acidity,
        "citric.acid": citric_acid,
        "residual.sugar": residual_sugar,
        "chlorides": chlorides,
        "free.sulfur.dioxide": free_sulfur_dioxide,
        "total.sulfur.dioxide": total_sulfur_dioxide,
        "density": density,
        "pH": ph,
        "sulphates": sulphates,
        "alcohol": alcohol,
    }])

    input_df = input_df[features]

    input_df = input_df.clip(
        lower=lower_bound[features],
        upper=upper_bound[features],
        axis=1,
    )

    predicted_quality = regression_model.predict(
        input_df
    )[0]

    st.session_state.input_wine = input_df
    st.session_state.hasil_quality = float(predicted_quality)
    st.session_state.hasil_kategori = None
    st.session_state.hasil_cluster = None

if st.session_state.hasil_quality is not None:
    st.success("Tahap 1 berhasil dijalankan.")

    st.metric(
        "Prediksi Nilai Quality",
        f"{st.session_state.hasil_quality:.2f}",
    )

    if st.session_state.hasil_quality >= 6:
        st.info("Wine cenderung memiliki kualitas yang baik.")
    else:
        st.info("Wine cenderung memiliki kualitas yang rendah.")


# =========================================================
# 13. TAHAP 2 - PREDIKSI KATEGORI
# =========================================================

if st.session_state.hasil_quality is not None:
    st.markdown("---")
    st.subheader("Tahap 2 - Prediksi Kategori Kualitas")

    tombol_kategori = st.button(
        "2. Prediksi Kategori Kualitas",
        use_container_width=True,
    )

    if tombol_kategori:
        input_df = st.session_state.input_wine

        pred = int(
            classification_model.predict(input_df)[0]
        )

        prob = classification_model.predict_proba(
            input_df
        )[0]

        classes = list(classification_model.classes_)

        probability_by_class = {
            int(label): float(probability)
            for label, probability in zip(classes, prob)
        }

        st.session_state.hasil_kategori = {
            "kode": pred,
            "nama": "Baik" if pred == 1 else "Rendah",
            "rendah": probability_by_class.get(0, 0.0),
            "baik": probability_by_class.get(1, 0.0),
        }

        st.session_state.hasil_cluster = None

    if st.session_state.hasil_kategori is not None:
        hasil_kategori = st.session_state.hasil_kategori

        st.success("Tahap 2 berhasil dijalankan.")

        st.metric(
            "Kategori Kualitas",
            hasil_kategori["nama"],
        )

        st.write(
            f"Probabilitas Rendah: "
            f"**{hasil_kategori['rendah']:.2%}**"
        )

        st.write(
            f"Probabilitas Baik: "
            f"**{hasil_kategori['baik']:.2%}**"
        )


# =========================================================
# 14. TAHAP 3 - PREDIKSI CLUSTER
# =========================================================

if st.session_state.hasil_kategori is not None:
    st.markdown("---")
    st.subheader("Tahap 3 - Prediksi Cluster")

    tombol_cluster = st.button(
        "3. Prediksi Cluster",
        use_container_width=True,
    )

    if tombol_cluster:
        input_df = st.session_state.input_wine
        cluster_input = input_df[cluster_features]
        cluster_scaled = cluster_scaler.transform(
            cluster_input
        )

        st.session_state.hasil_cluster = int(
            kmeans_model.predict(cluster_scaled)[0]
        )

    if st.session_state.hasil_cluster is not None:
        st.success("Tahap 3 berhasil dijalankan.")

        cluster_id = st.session_state.hasil_cluster

        st.metric(
            "Hasil Cluster",
            f"Cluster {cluster_id + 1}",
        )

        keterangan_cluster = {
            0: "Kelompok wine dengan rata-rata kualitas paling rendah.",
            1: "Kelompok wine dengan rata-rata kualitas paling tinggi.",
            2: "Kelompok wine dengan rata-rata kualitas menengah.",
        }

        st.info(
            keterangan_cluster.get(
                cluster_id,
                "Keterangan cluster tidak tersedia.",
            )
        )


# =========================================================
# 15. RESET
# =========================================================

if st.session_state.hasil_quality is not None:
    st.markdown("---")

    if st.button(
        "Reset Prediksi",
        use_container_width=True,
    ):
        st.session_state.input_wine = None
        st.session_state.hasil_quality = None
        st.session_state.hasil_kategori = None
        st.session_state.hasil_cluster = None
        st.rerun()
