import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, mean_absolute_error,
    mean_squared_error, r2_score, silhouette_score
)

# ------------------------------------------------------------
# Konfigurasi aplikasi
# ------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {background: #0b1220; color: #e8eef7;}
[data-testid="stSidebar"] {background: #111c2f;}
.block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1500px;}
div[data-testid="stMetric"] {
    background: #142238; border: 1px solid #263b58;
    padding: 15px; border-radius: 12px;
}
.hero {
    padding: 1.6rem 1.8rem; border-radius: 18px;
    background: linear-gradient(115deg,#142b49,#183b5b);
    border: 1px solid #2a4d70; margin-bottom: 1rem;
}
.small-note {color:#a9bbd0; font-size:0.9rem;}
div[data-testid="stDataFrame"] {border: 1px solid #263b58; border-radius: 10px;}
</style>
""", unsafe_allow_html=True)

DATA_PATH = "data/student-mat.csv"
THRESHOLD = 10
RANDOM_STATE = 42
CLASS_ORDER = ["Belum mencapai batas", "Mencapai batas"]

# ------------------------------------------------------------
# Data loading dan pembersihan
# ------------------------------------------------------------
@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file, sep=";")
    return pd.read_csv(DATA_PATH, sep=";")

@st.cache_data
def prepare_data(df):
    data = df.copy()
    data.columns = [str(c).strip() for c in data.columns]
    if "G3" not in data.columns:
        raise ValueError("Dataset harus memiliki kolom target G3.")
    data["G3"] = pd.to_numeric(data["G3"], errors="coerce")
    data = data.dropna(subset=["G3"]).drop_duplicates()
    data["G3_category"] = np.where(
        data["G3"] >= THRESHOLD, "Mencapai batas", "Belum mencapai batas"
    )
    return data

def make_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ], remainder="drop")

def feature_frame(df, include_grades=True):
    excluded = ["G3", "G3_category"]
    if not include_grades:
        excluded += ["G1", "G2"]
    return df.drop(columns=[c for c in excluded if c in df.columns])

@st.cache_resource
def classification_experiment(df, include_grades=True, use_pca=False):
    X = feature_frame(df, include_grades)
    y = df["G3_category"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    estimators = {
        "Support Vector Machine (SVM)": SVC(
            C=1.0, kernel="rbf", class_weight="balanced"
        ),
        # Entropy digunakan sebagai pendekatan pohon berbasis information gain.
        # Ini bukan implementasi C4.5/Gain Ratio yang identik.
        "Decision Tree (Entropy)": DecisionTreeClassifier(
            criterion="entropy", max_depth=5, random_state=RANDOM_STATE,
            class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE,
            class_weight="balanced"
        ),
        "Gaussian Naive Bayes": GaussianNB()
    }

    rows, fitted, predictions = [], {}, {}
    for name, estimator in estimators.items():
        steps = [("preprocess", make_preprocessor(X_train))]
        if use_pca:
            steps.append(("pca", PCA(n_components=0.95, svd_solver="full")))
        steps.append(("model", estimator))
        pipe = Pipeline(steps)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision (macro)": precision_score(y_test, pred, average="macro", zero_division=0),
            "Recall (macro)": recall_score(y_test, pred, average="macro", zero_division=0),
            "F1-Score (macro)": f1_score(y_test, pred, average="macro", zero_division=0)
        })
        fitted[name] = pipe
        predictions[name] = pred

    result = pd.DataFrame(rows).sort_values("F1-Score (macro)", ascending=False)
    return result, fitted, X_test, y_test, predictions

@st.cache_resource
def regression_experiment(df, include_grades=True):
    X = feature_frame(df, include_grades)
    y = df["G3"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    estimators = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE
        )
    }
    rows = []
    for name, estimator in estimators.items():
        pipe = Pipeline([
            ("preprocess", make_preprocessor(X_train)),
            ("model", estimator)
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R²": r2_score(y_test, pred)
        })
    return pd.DataFrame(rows).sort_values("RMSE")

def apply_dark_axes(fig, axes):
    fig.patch.set_facecolor("#0b1220")
    for ax in np.array(axes, dtype=object).ravel():
        ax.set_facecolor("#142238")
        ax.tick_params(colors="#e8eef7")
        ax.xaxis.label.set_color("#e8eef7")
        ax.yaxis.label.set_color("#e8eef7")
        ax.title.set_color("#e8eef7")
        for spine in ax.spines.values():
            spine.set_color("#52657d")
        leg = ax.get_legend()
        if leg:
            leg.get_frame().set_facecolor("#142238")
            leg.get_frame().set_edgecolor("#52657d")
            for t in leg.get_texts():
                t.set_color("#e8eef7")
    return fig

def show_home(df):
    st.markdown("""
    <div class="hero">
      <h1>🎓 Student Performance Intelligence</h1>
      <p class="small-note">Exploratory data analysis, preprocessing, dimensionality reduction,
      classification, regression, and clustering.</p>
    </div>
    """, unsafe_allow_html=True)
    st.write("Aplikasi analisis performa siswa pada mata pelajaran Matematika menggunakan dataset Student Performance.")
    a,b,c,d = st.columns(4)
    a.metric("Jumlah siswa", f"{len(df):,}")
    b.metric("Atribut asli", "33")
    c.metric("Rata-rata G3", f"{df['G3'].mean():.2f}/20")
    d.metric("Median G3", f"{df['G3'].median():.0f}/20")
    st.subheader("Ruang lingkup analisis")
    st.markdown("""
    - Data understanding, data cleaning, dan exploratory data analysis.
    - Encoding fitur kategorikal dan standardisasi fitur numerik.
    - PCA untuk reduksi dimensi dan visualisasi.
    - Klasifikasi menggunakan SVM, Decision Tree berbasis entropy, Random Forest, dan Naive Bayes.
    - Regresi untuk estimasi nilai G3 serta K-Means untuk clustering.
    """)
    st.info("Kategori klasifikasi merupakan definisi operasional kelompok: G3 ≥ 10 = Mencapai batas; G3 < 10 = Belum mencapai batas. Ini bukan pernyataan standar kelulusan resmi.")
    st.caption("Kelompok UAS: Tantri Pramudita (241011402325) · Muhamad Adriansyah (241011401865) · Andika Mas Pangestu (241011403227)")

def show_overview(df):
    st.title("Dataset Overview")
    a,b,c = st.columns(3)
    a.metric("Baris", len(df))
    b.metric("Kolom termasuk target turunan", len(df.columns))
    c.metric("Duplikasi tersisa", int(df.duplicated().sum()))
    st.caption("Dataset asli memiliki 33 atribut. Kolom G3_category adalah target turunan yang dibuat untuk eksperimen klasifikasi.")
    st.subheader("Preview data")
    st.dataframe(df.head(15), use_container_width=True)
    st.subheader("Informasi atribut")
    info = pd.DataFrame({
        "Atribut": df.columns,
        "Tipe data": [str(t) for t in df.dtypes],
        "Missing values": [int(df[c].isna().sum()) for c in df.columns],
        "Unique values": [int(df[c].nunique()) for c in df.columns]
    })
    st.dataframe(info, use_container_width=True)
    st.subheader("Statistik deskriptif")
    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

def show_eda(df):
    st.title("Exploratory Data Analysis")
    left,right = st.columns(2)
    with left:
        st.subheader("Distribusi nilai akhir (G3)")
        fig, ax = plt.subplots()
        sns.histplot(df["G3"], bins=11, kde=True, ax=ax, color="#60a5fa")
        ax.set_xlabel("Nilai G3")
        ax.set_ylabel("Jumlah siswa")
        apply_dark_axes(fig, [ax])
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.subheader("Kategori performa")
        counts = df["G3_category"].value_counts().reindex(CLASS_ORDER)
        fig, ax = plt.subplots()
        counts.plot(kind="bar", ax=ax, color=["#f59e0b", "#34d399"])
        ax.set_ylabel("Jumlah siswa")
        ax.tick_params(axis="x", rotation=12)
        apply_dark_axes(fig, [ax])
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Korelasi atribut numerik")
    numeric = df.select_dtypes(include=np.number)
    fig, ax = plt.subplots(figsize=(12,7))
    sns.heatmap(
        numeric.corr(), cmap="vlag", center=0, ax=ax,
        annot=False, linewidths=.25, cbar_kws={"shrink": .8}
    )
    apply_dark_axes(fig, [ax])
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Hubungan atribut dengan nilai akhir")
    options = [c for c in ["G1","G2","studytime","failures","absences"] if c in df.columns]
    selected = st.selectbox("Pilih atribut", options)
    fig, ax = plt.subplots()
    sns.scatterplot(
        data=df, x=selected, y="G3", hue="G3_category",
        palette={"Belum mencapai batas":"#60a5fa", "Mencapai batas":"#f59e0b"},
        alpha=.8, ax=ax
    )
    apply_dark_axes(fig, [ax])
    st.pyplot(fig)
    plt.close(fig)

def show_preprocessing(df):
    st.title("Data Cleaning & Preprocessing")
    st.write("Pembersihan awal dilakukan dengan memeriksa duplikasi, missing values, dan memastikan target G3 bertipe numerik.")
    report = pd.DataFrame({
        "Pemeriksaan": ["Jumlah data", "Duplikasi", "Missing values total", "Nilai G3 minimum", "Nilai G3 maksimum"],
        "Hasil": [len(df), int(df.duplicated().sum()), int(df.isna().sum().sum()), df.G3.min(), df.G3.max()]
    })
    st.dataframe(report, use_container_width=True)
    st.subheader("Alur preprocessing")
    st.markdown("""
    1. Memisahkan fitur (X) dan target (y).
    2. Membagi data menjadi training 80% dan testing 20%.
    3. Imputasi numerik menggunakan median dan kategorikal menggunakan modus.
    4. StandardScaler pada fitur numerik.
    5. One-Hot Encoding pada fitur kategorikal.
    6. Transformasi dipelajari dari data training melalui Pipeline untuk mencegah data leakage.
    """)
    st.subheader("PCA – visualisasi dua komponen")
    X = feature_frame(df, include_grades=True)
    pre = make_preprocessor(X)
    transformed = pre.fit_transform(X)
    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca2.fit_transform(transformed)
    explained = pca2.explained_variance_ratio_
    total = explained.sum()
    m1,m2,m3 = st.columns(3)
    m1.metric("Variansi PC1", f"{explained[0]*100:.2f}%")
    m2.metric("Variansi PC2", f"{explained[1]*100:.2f}%")
    m3.metric("Total 2 komponen", f"{total*100:.2f}%")
    plot_df = pd.DataFrame(coords, columns=["PC1","PC2"])
    plot_df["Kategori"] = df["G3_category"].values
    fig, ax = plt.subplots(figsize=(9,5))
    sns.scatterplot(
        data=plot_df, x="PC1", y="PC2", hue="Kategori",
        palette={"Belum mencapai batas":"#60a5fa", "Mencapai batas":"#f59e0b"},
        alpha=.8, ax=ax
    )
    apply_dark_axes(fig, [ax])
    st.pyplot(fig)
    plt.close(fig)
    st.info(f"Dua komponen pertama menjelaskan {total*100:.2f}% variasi pada data hasil preprocessing. Variasi yang tidak dijelaskan oleh dua komponen ini tetap berada pada komponen lainnya.")
    st.caption("Grafik ini adalah visualisasi eksploratif. Perbandingan performa model dengan dan tanpa PCA tersedia pada menu PCA Experiment.")

def show_classification(df):
    st.title("Classification Models")
    include = st.toggle(
        "Gunakan G1 dan G2 sebagai fitur", value=True,
        help="G1 dan G2 adalah nilai periode sebelumnya. Nonaktifkan untuk melihat skenario tanpa nilai periode sebelumnya."
    )
    results, models, X_test, y_test, predictions = classification_experiment(df, include, False)
    st.caption("Target: G3_category | Train-test: 80:20 | Random state: 42 | Stratified split")
    st.dataframe(
        results.style.format({c:"{:.3f}" for c in results.columns if c != "Model"}),
        use_container_width=True
    )
    best = results.iloc[0]["Model"]
    st.success(f"F1-score macro tertinggi pada eksperimen ini: {best}")
    chosen = st.selectbox("Lihat detail model", list(models.keys()), index=list(models.keys()).index(best))
    pred = predictions[chosen]
    cm = confusion_matrix(y_test, pred, labels=CLASS_ORDER)
    fig, ax = plt.subplots()
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER, ax=ax
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    apply_dark_axes(fig, [ax])
    st.subheader("Confusion Matrix")
    st.pyplot(fig)
    plt.close(fig)
    with st.expander("Classification report"):
        st.text(classification_report(y_test, pred, labels=CLASS_ORDER, zero_division=0))
    if chosen == "Decision Tree (Entropy)":
        st.warning("Catatan akademik: model ini memakai criterion='entropy' (information gain). Ini merupakan pohon keputusan berbasis entropy, bukan implementasi C4.5 lengkap yang menggunakan Gain Ratio. Jika dosen mensyaratkan C4.5 persis, implementasi Gain Ratio khusus perlu ditambahkan.")

def show_pca_experiment(df):
    st.title("PCA Experiment: Before vs After")
    st.write("Membandingkan performa klasifikasi tanpa PCA dan dengan PCA. Kedua eksperimen memakai train-test split dan random state yang sama.")
    include = st.toggle("Gunakan G1 dan G2 sebagai fitur", value=True, key="pca_grades")
    with st.spinner("Melatih model tanpa PCA dan dengan PCA..."):
        base, _, _, _, _ = classification_experiment(df, include, False)
        reduced, _, _, _, _ = classification_experiment(df, include, True)
    a = base.copy()
    a["Eksperimen"] = "Tanpa PCA"
    b = reduced.copy()
    b["Eksperimen"] = "Dengan PCA (95% variance)"
    combined = pd.concat([a,b], ignore_index=True)
    st.dataframe(
        combined[["Model","Eksperimen","Accuracy","Precision (macro)","Recall (macro)","F1-Score (macro)"]]
        .style.format({c:"{:.3f}" for c in ["Accuracy","Precision (macro)","Recall (macro)","F1-Score (macro)"]}),
        use_container_width=True
    )
    st.subheader("Perbandingan F1-score macro")
    pivot = combined.pivot(index="Model", columns="Eksperimen", values="F1-Score (macro)")
    st.bar_chart(pivot)
    st.info("PCA pada pipeline mempertahankan komponen sebanyak yang diperlukan untuk mencapai sekurang-kurangnya 95% cumulative explained variance pada data training. Hasil PCA bisa meningkatkan atau menurunkan performa; kesimpulan harus mengikuti hasil eksperimen.")
    st.caption("PCA dipelajari hanya dari data training di dalam pipeline sehingga data testing tidak ikut menentukan komponen.")

def show_regression(df):
    st.title("Regression Models")
    include = st.toggle("Gunakan G1 dan G2 sebagai fitur", value=True, key="reg_grade")
    results = regression_experiment(df, include)
    st.caption("Target numerik: G3 (0–20). Train-test split: 80:20.")
    st.dataframe(results.style.format({c:"{:.3f}" for c in results.columns if c != "Model"}), use_container_width=True)
    st.info("MAE, MSE, dan RMSE semakin kecil semakin baik. R² yang mendekati 1 menunjukkan model menjelaskan variasi target dengan lebih baik.")

def show_clustering(df):
    st.title("K-Means Clustering")
    features = [c for c in ["G1","G2","studytime","failures","absences","goout","freetime"] if c in df.columns]
    X = df[features].copy()
    X_scaled = StandardScaler().fit_transform(X)
    k = st.slider("Jumlah cluster (K)", 2, 8, 3)
    model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    clusters = model.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, clusters)
    a,b = st.columns(2)
    a.metric("Silhouette Score", f"{score:.3f}")
    b.metric("Jumlah cluster", k)
    out = df[features].copy()
    out["Cluster"] = clusters
    st.subheader("Distribusi anggota cluster")
    st.bar_chart(out["Cluster"].value_counts().sort_index())
    st.subheader("Rata-rata karakteristik per cluster")
    st.dataframe(out.groupby("Cluster")[features].mean().round(2), use_container_width=True)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    plot_df = pd.DataFrame(coords, columns=["PC1","PC2"])
    plot_df["Cluster"] = clusters.astype(str)
    fig, ax = plt.subplots()
    sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="Cluster", palette="tab10", ax=ax)
    apply_dark_axes(fig, [ax])
    st.pyplot(fig)
    plt.close(fig)
    if score < 0.25:
        st.warning("Silhouette Score menunjukkan pemisahan cluster relatif lemah. Interpretasikan cluster secara hati-hati dan jangan menyebut hasil pengelompokan sangat baik.")
    else:
        st.info("Periksa profil rata-rata tiap cluster untuk memahami karakteristik kelompok yang terbentuk.")
    st.caption("K-Means adalah unsupervised learning: pembentukan cluster tidak menggunakan label G3_category.")

def show_prediction(df):
    st.title("Student Performance Prediction")
    st.write("Masukkan karakteristik siswa untuk memperkirakan kategori performa. Hasil prediksi bukan keputusan akademik.")
    include = st.toggle("Model menggunakan G1 dan G2", value=True, key="pred_grades")
    _, models, _, _, _ = classification_experiment(df, include, False)
    model_name = st.selectbox("Pilih model", list(models.keys()))
    model = models[model_name]
    feature_cols = feature_frame(df, include).columns.tolist()
    input_values = {}
    with st.form("prediction_form"):
        st.subheader("Input karakteristik siswa")
        cols = st.columns(2)
        for i, col in enumerate(feature_cols):
            series = df[col]
            with cols[i % 2]:
                if pd.api.types.is_numeric_dtype(series):
                    lo, hi = float(series.min()), float(series.max())
                    default = float(series.median())
                    if lo == hi:
                        input_values[col] = st.number_input(col, value=default)
                    elif pd.api.types.is_integer_dtype(series):
                        input_values[col] = st.number_input(
                            col, min_value=int(lo), max_value=int(hi),
                            value=int(default), step=1
                        )
                    else:
                        input_values[col] = st.number_input(
                            col, min_value=lo, max_value=hi, value=default
                        )
                else:
                    options = sorted(series.dropna().astype(str).unique().tolist())
                    input_values[col] = st.selectbox(col, options)
        submitted = st.form_submit_button("Prediksi performa siswa", type="primary")
    if submitted:
        row = pd.DataFrame([input_values], columns=feature_cols)
        for c in row.columns:
            if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
                row[c] = pd.to_numeric(row[c])
        prediction = model.predict(row)[0]
        st.success(f"Hasil prediksi: **{prediction}**")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(row)[0]
            prob_df = pd.DataFrame({
                "Kategori": model.classes_,
                "Probabilitas": probabilities
            })
            st.dataframe(prob_df.style.format({"Probabilitas":"{:.1%}"}), use_container_width=True)

def main():
    st.sidebar.title("🎓 Student Performance")
    st.sidebar.caption("Machine Learning Web Application")
    uploaded = st.sidebar.file_uploader("Upload dataset CSV (opsional)", type=["csv"])
    page = st.sidebar.radio("Navigasi", [
        "Home", "Dataset Overview", "EDA", "Preprocessing & PCA",
        "PCA Experiment", "Classification", "Regression",
        "K-Means Clustering", "Prediction"
    ])
    try:
        raw = load_data(uploaded)
        df = prepare_data(raw)
    except Exception as e:
        st.error(f"Gagal membaca dataset: {e}")
        st.stop()

    st.sidebar.divider()
    st.sidebar.caption("Kelompok UAS Machine Learning")
    st.sidebar.caption("Tantri Pramudita · 241011402325")
    st.sidebar.caption("Muhamad Adriansyah · 241011401865")
    st.sidebar.caption("Andika Mas Pangestu · 241011403227")

    pages = {
        "Home": show_home,
        "Dataset Overview": show_overview,
        "EDA": show_eda,
        "Preprocessing & PCA": show_preprocessing,
        "PCA Experiment": show_pca_experiment,
        "Classification": show_classification,
        "Regression": show_regression,
        "K-Means Clustering": show_clustering,
        "Prediction": show_prediction
    }
    pages[page](df)

if __name__ == "__main__":
    main()
