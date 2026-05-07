"""
Aplikasi Prediksi Harga Rumah - Berbasis Model Orange Decision Tree
====================================================================
Dataset: Real Estate Taiwan (Prediksi Harga Rumah)
Model   : Orange Decision Tree (TreeModel / Regression)

CATATAN DEVELOPER:
- Nama fitur di FEATURE_CONFIG sudah disesuaikan secara otomatis
  dengan nama variabel yang terdeteksi di dalam file pickle Orange.
- Target prediksi: Y house price of unit area
  (harga per satuan luas, dalam 10.000 New Taiwan Dollar / ping)
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI FITUR
# Nama fitur HARUS PERSIS SAMA dengan nama variabel saat training di Orange.
# Urutan juga harus sesuai urutan kolom di dataset Orange.
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_CONFIG = {
    "X1 transaction date": {
        "type": "numeric",
        "input": "slider",
        "label": "X1 — Tanggal Transaksi (tahun desimal, mis. 2013.500)",
        "min": 2012.0,
        "max": 2014.0,
        "default": 2013.5,
        "step": 0.083,
    },
    "X2 house age": {
        "type": "numeric",
        "input": "slider",
        "label": "X2 — Umur Bangunan (tahun)",
        "min": 0.0,
        "max": 45.0,
        "default": 15.0,
        "step": 0.5,
    },
    "X3 distance to the nearest MRT station": {
        "type": "numeric",
        "input": "number",
        "label": "X3 — Jarak ke Stasiun MRT Terdekat (meter)",
        "min": 0.0,
        "max": 7000.0,
        "default": 500.0,
        "step": 10.0,
    },
    "X4 number of convenience stores": {
        "type": "numeric",
        "input": "slider",
        "label": "X4 — Jumlah Minimarket dalam Radius Jalan",
        "min": 0,
        "max": 10,
        "default": 4,
        "step": 1,
    },
    "X5 latitude": {
        "type": "numeric",
        "input": "number",
        "label": "X5 — Latitude",
        "min": 24.93,
        "max": 25.01,
        "default": 24.97,
        "step": 0.0001,
        "format": "%.5f",
    },
    "X6 longitude": {
        "type": "numeric",
        "input": "number",
        "label": "X6 — Longitude",
        "min": 121.47,
        "max": 121.57,
        "default": 121.53,
        "step": 0.0001,
        "format": "%.5f",
    },
}

TARGET_NAME = "Y house price of unit area"
TARGET_UNIT = "10.000 NT$ / ping (satuan luas Taiwan)"

# Path model relatif — kompatibel Streamlit Cloud
MODEL_PATH = Path(__file__).parent / "model_orange.pickle"


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Memuat model Decision Tree...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH}\n\n"
            "Pastikan file 'model_orange.pickle' berada di folder yang sama "
            "dengan app.py dan sudah di-upload ke GitHub repository."
        )
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────────────────────────────────────────
def create_input_form():
    input_data = {}
    submitted = False

    with st.form("prediction_form"):
        st.subheader("📝 Masukkan Data Properti")

        col1, col2 = st.columns(2)
        items = list(FEATURE_CONFIG.items())

        for i, (feature_name, cfg) in enumerate(items):
            target_col = col1 if i % 2 == 0 else col2
            label = cfg.get("label", feature_name)

            with target_col:
                if cfg["type"] == "numeric":
                    if cfg.get("input") == "slider":
                        val = st.slider(
                            label=label,
                            min_value=float(cfg["min"]),
                            max_value=float(cfg["max"]),
                            value=float(cfg["default"]),
                            step=float(cfg.get("step", 1)),
                        )
                    else:
                        val = st.number_input(
                            label=label,
                            min_value=float(cfg["min"]),
                            max_value=float(cfg["max"]),
                            value=float(cfg["default"]),
                            step=float(cfg.get("step", 1)),
                            format=cfg.get("format", "%.2f"),
                        )
                    input_data[feature_name] = val

                elif cfg["type"] == "categorical":
                    input_data[feature_name] = st.selectbox(
                        label=label,
                        options=cfg["options"],
                    )

        submitted = st.form_submit_button("🔮 Prediksi Harga", use_container_width=True)

    return input_data, submitted


# ─────────────────────────────────────────────────────────────────────────────
# BUILD DATAFRAME
# ─────────────────────────────────────────────────────────────────────────────
def build_input_dataframe(input_data: dict) -> pd.DataFrame:
    ordered = {k: input_data[k] for k in FEATURE_CONFIG.keys()}
    return pd.DataFrame([ordered])


# ─────────────────────────────────────────────────────────────────────────────
# PREDIKSI — ORANGE NATIVE (primary, karena model adalah Orange TreeModel)
# ─────────────────────────────────────────────────────────────────────────────
def predict_with_orange_fallback(model, input_df: pd.DataFrame):
    """
    Konversi DataFrame ke Orange.data.Table lalu jalankan prediksi.
    Ini adalah metode utama untuk model yang berasal dari Orange Data Mining.
    """
    try:
        import Orange.data
    except ImportError:
        raise ImportError(
            "Library orange3 tidak tersedia di environment ini.\n"
            "Tambahkan 'orange3' ke requirements.txt dan pastikan sudah terinstall."
        )

    orange_attrs = []
    for feature_name, cfg in FEATURE_CONFIG.items():
        if cfg["type"] == "numeric":
            if "transaction date" in feature_name:
                # Orange menyimpan X1 sebagai TimeVariable — gunakan ContinuousVariable
                # agar kompatibel saat inferensi tanpa domain asli.
                orange_attrs.append(Orange.data.ContinuousVariable(feature_name))
            else:
                orange_attrs.append(Orange.data.ContinuousVariable(feature_name))
        elif cfg["type"] == "categorical":
            orange_attrs.append(
                Orange.data.DiscreteVariable(feature_name, values=cfg["options"])
            )

    domain = Orange.data.Domain(orange_attrs)

    row = []
    for feature_name, cfg in FEATURE_CONFIG.items():
        val = input_df[feature_name].iloc[0]
        if cfg["type"] == "categorical":
            row.append(float(cfg["options"].index(val)))
        else:
            row.append(float(val))

    X = np.array([row], dtype=float)
    orange_table = Orange.data.Table.from_numpy(domain, X)
    result = model(orange_table)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# PREDIKSI — UTAMA
# ─────────────────────────────────────────────────────────────────────────────
def predict_with_model(model, input_df: pd.DataFrame):
    """
    Urutan percobaan:
    1. Orange native  (primary — model ini adalah Orange TreeModel)
    2. scikit-learn   (fallback)
    """
    # --- Pendekatan 1: Orange native ---
    try:
        result = predict_with_orange_fallback(model, input_df)
        return result, "orange"
    except ImportError as e:
        orange_error = f"orange3 tidak tersedia: {e}"
    except Exception as e:
        orange_error = str(e)

    # --- Pendekatan 2: scikit-learn-like ---
    try:
        result = model.predict(input_df)
        return result, "sklearn"
    except Exception as e_sklearn:
        raise RuntimeError(
            f"Prediksi gagal dengan kedua metode.\n\n"
            f"Orange error : {orange_error}\n\n"
            f"sklearn error: {e_sklearn}\n\n"
            "Pastikan nama fitur di FEATURE_CONFIG sesuai dengan data training di Orange."
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAMPILAN HASIL
# ─────────────────────────────────────────────────────────────────────────────
def display_result(result, method: str, input_df: pd.DataFrame):
    st.divider()
    st.subheader("📊 Hasil Prediksi")

    with st.expander("🔍 Data Input Anda", expanded=True):
        disp = input_df.copy()
        disp.index = ["Input"]
        st.dataframe(disp, use_container_width=True)

    # Ekstrak nilai prediksi
    try:
        if hasattr(result, "__iter__"):
            pred_value = float(np.array(result).ravel()[0])
        else:
            pred_value = float(result)
    except Exception:
        pred_value = result

    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.success(f"✅ Prediksi **{TARGET_NAME}**\n\n# {pred_value:,.2f}")
    with col_b:
        st.info(f"**Satuan:**\n{TARGET_UNIT}")

    # Interpretasi sederhana berdasarkan distribusi dataset
    if isinstance(pred_value, (int, float)):
        if pred_value < 20:
            interp = "🟢 Di bawah rata-rata pasar"
        elif pred_value < 40:
            interp = "🟡 Kisaran rata-rata pasar"
        elif pred_value < 60:
            interp = "🟠 Di atas rata-rata pasar"
        else:
            interp = "🔴 Properti premium"
        st.markdown(f"**Interpretasi:** {interp}")

    method_label = "Orange native (TreeModel)" if method == "orange" else "scikit-learn compatible"
    st.caption(f"_Metode prediksi: {method_label}_")


# ─────────────────────────────────────────────────────────────────────────────
# HALAMAN UTAMA
# ─────────────────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Prediksi Harga Rumah",
        page_icon="🏡",
        layout="centered",
    )

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.title("🏡 Panduan Penggunaan")
        st.markdown(
            """
            1. **Isi semua input** di form utama.
            2. Klik tombol **🔮 Prediksi Harga**.
            3. Hasil prediksi muncul di bawah form.

            ---
            **Tentang Dataset**

            Dataset: *Real Estate Valuation* (Taiwan)
            — 414 transaksi properti tahun 2012–2013.

            **Fitur:**
            - X1 — Tanggal transaksi (desimal)
            - X2 — Umur bangunan (tahun)
            - X3 — Jarak ke stasiun MRT (meter)
            - X4 — Jumlah minimarket terdekat
            - X5 — Latitude
            - X6 — Longitude

            **Target:**
            Y — Harga per satuan luas
            *(10.000 NT$ / ping)*

            ---
            **Tentang Model**

            Model dimuat dari `model_orange.pickle`
            di GitHub repository yang sama.

            Algoritma: **Decision Tree**
            (Orange TreeModel, regresi).
            """
        )
        st.caption("Streamlit Cloud | Orange Data Mining")

    # ── Header ───────────────────────────────────────────────────────────────
    st.title("🏡 Aplikasi Prediksi Harga Rumah")
    st.markdown(
        "Aplikasi ini menggunakan model machine learning hasil training dari "
        "**Orange Data Mining** dan dijalankan melalui **Streamlit Cloud**."
    )
    st.markdown(
        "> **Dataset:** Real Estate Valuation, Taiwan — "
        "prediksi harga properti berdasarkan lokasi & karakteristik bangunan."
    )
    st.divider()

    # ── Load model ────────────────────────────────────────────────────────────
    try:
        model = load_model()
        st.sidebar.success("✅ Model berhasil dimuat")
        st.sidebar.caption(f"Tipe model: `{type(model).__name__}`")
    except FileNotFoundError as e:
        st.error(f"❌ File model tidak ditemukan.\n\n```\n{e}\n```")
        st.stop()
    except Exception as e:
        st.error(f"❌ Gagal memuat model.\n\n```\n{e}\n```")
        st.stop()

    # ── Form & Prediksi ───────────────────────────────────────────────────────
    input_data, submitted = create_input_form()

    if submitted:
        input_df = build_input_dataframe(input_data)
        with st.spinner("Menjalankan prediksi..."):
            try:
                result, method = predict_with_model(model, input_df)
                display_result(result, method, input_df)
            except RuntimeError as e:
                st.error(f"❌ Prediksi gagal.\n\n```\n{e}\n```")
                st.markdown(
                    "**Kemungkinan penyebab:**\n"
                    "- Library `orange3` tidak terinstall → pastikan ada di `requirements.txt`.\n"
                    "- Nama atau urutan fitur tidak cocok dengan data training.\n"
                    "- Versi Orange berbeda antara training dan deployment.\n\n"
                    "Periksa `FEATURE_CONFIG` di `app.py`."
                )
            except Exception as e:
                st.error(f"❌ Kesalahan tidak terduga.\n\n```\n{e}\n```")


if __name__ == "__main__":
    main()
