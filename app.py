"""Aplikasi Streamlit untuk prediksi konsumsi energi peralatan rumah tangga (Wh)."""

from datetime import date
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Konsumsi Energi Rumah Tangga",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "energy_model_uas.joblib"
FEATURES_PATH = APP_DIR / "feature_names_uas.joblib"

DAY_NAMES_ID = [
    "Senin",
    "Selasa",
    "Rabu",
    "Kamis",
    "Jumat",
    "Sabtu",
    "Minggu",
]

FEATURE_META: dict[str, tuple[str, str, float, float, float]] = {
    "lights": ("Lampu (lights)", "Wh", 0.0, 70.0, 0.0),
    "T1": ("Suhu Dapur (T1)", "°C", 16.0, 27.0, 21.60),
    "RH_1": ("Kelembapan Dapur (RH_1)", "%", 25.0, 65.0, 39.66),
    "T2": ("Suhu Ruang Keluarga (T2)", "°C", 16.0, 30.0, 20.00),
    "RH_2": ("Kelembapan Ruang Keluarga (RH_2)", "%", 20.0, 60.0, 40.50),
    "T3": ("Suhu Ruang Cuci (T3)", "°C", 17.0, 30.0, 22.10),
    "RH_3": ("Kelembapan Ruang Cuci (RH_3)", "%", 28.0, 52.0, 38.53),
    "T4": ("Suhu Ruang Kerja (T4)", "°C", 15.0, 27.0, 20.67),
    "RH_4": ("Kelembapan Ruang Kerja (RH_4)", "%", 27.0, 52.0, 38.40),
    "T5": ("Suhu Kamar Mandi (T5)", "°C", 15.0, 26.0, 19.39),
    "RH_5": ("Kelembapan Kamar Mandi (RH_5)", "%", 29.0, 97.0, 49.09),
    "T6": ("Suhu Sisi Utara Luar (T6)", "°C", -7.0, 29.0, 7.30),
    "RH_6": ("Kelembapan Sisi Utara Luar (RH_6)", "%", 1.0, 100.0, 55.29),
    "T7": ("Suhu Ruang Setrika (T7)", "°C", 15.0, 26.0, 20.03),
    "RH_7": ("Kelembapan Ruang Setrika (RH_7)", "%", 23.0, 52.0, 34.86),
    "T8": ("Suhu Kamar Remaja 2 (T8)", "°C", 16.0, 28.0, 22.10),
    "RH_8": ("Kelembapan Kamar Remaja 2 (RH_8)", "%", 29.0, 60.0, 42.38),
    "T9": ("Suhu Kamar Orang Tua (T9)", "°C", 14.0, 25.0, 19.39),
    "RH_9": ("Kelembapan Kamar Orang Tua (RH_9)", "%", 29.0, 55.0, 40.90),
    "T_out": ("Suhu Luar Ruangan (T_out)", "°C", -5.0, 27.0, 6.92),
    "Press_mm_hg": ("Tekanan Udara (Press_mm_hg)", "mmHg", 729.0, 773.0, 756.10),
    "RH_out": ("Kelembapan Luar (RH_out)", "%", 24.0, 100.0, 83.67),
    "Windspeed": ("Kecepatan Angin (Windspeed)", "m/s", 0.0, 15.0, 3.67),
    "Visibility": ("Jarak Pandang (Visibility)", "km", 1.0, 66.0, 40.00),
    "Tdewpoint": ("Titik Embun (Tdewpoint)", "°C", -7.0, 16.0, 3.43),
}

# Kasus uji nyata dari split X_test (random_state=42) dataset energydata_complete.csv
PRESETS: dict[str, dict[str, Any]] = {
    "dini_hari": {
        "label": "Uji 1: Dini Hari (40 Wh)",
        "description": "Sampel uji X_test index ke-0 (2016-03-14 01:40, Senin). Lampu mati, suhu luar dingin.",
        "date": date(2016, 3, 14),
        "hour": 1,
        "actual_wh": 40.0,
        "values": {
            "lights": 0.0, "T1": 20.89, "RH_1": 35.40, "T2": 17.76, "RH_2": 39.1633,
            "T3": 20.29, "RH_3": 36.90, "T4": 19.76, "RH_4": 34.20, "T5": 18.60,
            "RH_5": 51.29, "T6": 1.1986, "RH_6": 63.8179, "T7": 21.60, "RH_7": 33.6633,
            "T8": 23.0688, "RH_8": 39.7475, "T9": 19.29, "RH_9": 39.03,
            "T_out": 1.7667, "Press_mm_hg": 768.90, "RH_out": 88.3333,
            "Windspeed": 2.3333, "Visibility": 63.0, "Tdewpoint": 0.0,
        },
    },
    "sore_normal": {
        "label": "Uji 2: Sore (120 Wh)",
        "description": "Sampel uji X_test (2016-03-22 19:30, Selasa). Lampu menyala 10 Wh saat malam tiba.",
        "date": date(2016, 3, 22),
        "hour": 19,
        "actual_wh": 120.0,
        "values": {
            "lights": 10.0, "T1": 22.50, "RH_1": 44.6967, "T2": 20.89, "RH_2": 40.59,
            "T3": 22.29, "RH_3": 38.26, "T4": 21.20, "RH_4": 34.6633, "T5": 19.20,
            "RH_5": 45.53, "T6": 8.6267, "RH_6": 35.0933, "T7": 19.60, "RH_7": 32.23,
            "T8": 23.0333, "RH_8": 37.90, "T9": 19.79, "RH_9": 39.29,
            "T_out": 7.55, "Press_mm_hg": 756.10, "RH_out": 78.50,
            "Windspeed": 3.50, "Visibility": 26.0, "Tdewpoint": 3.95,
        },
    },
    "puncak_siang": {
        "label": "Uji 3: Puncak Siang (900 Wh)",
        "description": "Sampel uji X_test (2016-04-04 15:40, Senin). Penggunaan peralatan rumah tangga tinggi.",
        "date": date(2016, 4, 4),
        "hour": 15,
        "actual_wh": 900.0,
        "values": {
            "lights": 0.0, "T1": 23.00, "RH_1": 43.1667, "T2": 22.20, "RH_2": 40.4267,
            "T3": 26.10, "RH_3": 38.93, "T4": 21.60, "RH_4": 41.5267, "T5": 20.89,
            "RH_5": 45.8333, "T6": 16.83, "RH_6": 12.73, "T7": 21.79, "RH_7": 36.4667,
            "T8": 24.6667, "RH_8": 42.5267, "T9": 20.70, "RH_9": 43.3333,
            "T_out": 14.7667, "Press_mm_hg": 749.2667, "RH_out": 59.6667,
            "Windspeed": 7.0, "Visibility": 40.0, "Tdewpoint": 7.0,
        },
    },
}

ROOM_GROUPS = [
    ("Dapur & Ruang Keluarga", ["T1", "RH_1", "T2", "RH_2"]),
    ("Ruang Cuci & Ruang Kerja", ["T3", "RH_3", "T4", "RH_4"]),
    ("Kamar Mandi & Sisi Utara", ["T5", "RH_5", "T6", "RH_6"]),
    ("Ruang Setrika, Kamar 2 & Orang Tua", ["T7", "RH_7", "T8", "RH_8", "T9", "RH_9"]),
]

WEATHER_KEYS = ["lights", "T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]


def inject_styles() -> None:
    """Apply clean light-first instrument styling with accessible contrast and focus rings."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F6F7F4;
            color: #141A16;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        .app-header {
            border-bottom: 1px solid #D9DDD4;
            padding-bottom: 1rem;
            margin-bottom: 1.25rem;
        }
        .app-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #141A16;
            margin: 0 0 0.35rem 0;
            line-height: 1.25;
        }
        .app-subtitle {
            font-size: 0.96rem;
            color: #4A554E;
            margin: 0;
            line-height: 1.5;
        }
        .surface-card {
            background-color: #FFFFFF;
            border: 1px solid #D9DDD4;
            border-radius: 10px;
            padding: 1.25rem 1.35rem;
            margin-bottom: 1rem;
        }
        .focal-card {
            background-color: #FFFFFF;
            border: 1px solid #D9DDD4;
            border-top: 4px solid #1B4332;
            border-radius: 10px;
            padding: 1.4rem 1.5rem;
            margin-bottom: 1rem;
        }
        .focal-label {
            font-size: 0.85rem;
            font-weight: 600;
            color: #4A554E;
            margin-bottom: 0.3rem;
        }
        .focal-value {
            font-size: 2.6rem;
            font-weight: 700;
            color: #141A16;
            font-variant-numeric: tabular-nums;
            line-height: 1.1;
            margin: 0.15rem 0 0.65rem 0;
        }
        .status-chip {
            display: inline-block;
            padding: 0.28rem 0.7rem;
            border-radius: 6px;
            font-size: 0.86rem;
            font-weight: 600;
            margin-bottom: 0.75rem;
        }
        .status-low {
            background-color: #DCFCE7;
            color: #166534;
        }
        .status-normal {
            background-color: #DBEAFE;
            color: #1E40AF;
        }
        .status-high {
            background-color: #FFEDD5;
            color: #9A3412;
        }
        .meta-row {
            font-size: 0.88rem;
            color: #4A554E;
            line-height: 1.5;
        }
        .stButton > button {
            min-height: 44px;
            border-radius: 8px;
            font-weight: 600;
            cursor: pointer;
        }
        .stButton > button:focus-visible,
        input:focus-visible,
        select:focus-visible {
            outline: 2px solid #1B4332 !important;
            outline-offset: 2px !important;
        }
        @media (prefers-reduced-motion: reduce) {
            * {
                transition: none !important;
                animation: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Memuat model Random Forest dari file joblib...")
def load_artifacts() -> tuple[Any, list[str]]:
    """Load the trained RandomForestRegressor and feature order once per server process."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di: {MODEL_PATH}"
        )
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"File urutan fitur tidak ditemukan di: {FEATURES_PATH}"
        )
    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    return model, list(feature_names)


def init_state() -> None:
    """Initialize session state with median baseline values and clean UI state."""
    if "initialized" in st.session_state:
        return
    st.session_state["input_date"] = date(2016, 3, 14)
    st.session_state["input_hour"] = 12
    for key, (_, _, _, _, default_val) in FEATURE_META.items():
        st.session_state[f"feat_{key}"] = float(default_val)
    st.session_state["active_preset_name"] = None
    st.session_state["actual_wh"] = None
    st.session_state["prediction_wh"] = None
    st.session_state["last_input_df"] = None
    st.session_state["initialized"] = True


def apply_preset(preset_key: str) -> None:
    """Populate all 27 feature inputs from a verified test row or median defaults."""
    if preset_key == "reset_median":
        st.session_state["input_date"] = date(2016, 3, 14)
        st.session_state["input_hour"] = 12
        for key, (_, _, _, _, default_val) in FEATURE_META.items():
            st.session_state[f"feat_{key}"] = float(default_val)
        st.session_state["active_preset_name"] = "Nilai Median Dataset"
        st.session_state["actual_wh"] = None
        return

    preset = PRESETS[preset_key]
    st.session_state["input_date"] = preset["date"]
    st.session_state["input_hour"] = int(preset["hour"])
    for key, val in preset["values"].items():
        st.session_state[f"feat_{key}"] = float(val)
    st.session_state["active_preset_name"] = preset["label"]
    st.session_state["actual_wh"] = float(preset["actual_wh"])


def build_inference_dataframe(feature_names: list[str]) -> pd.DataFrame:
    """Apply the exact Colab preprocessing: extract hour & day_of_week and order 27 columns."""
    selected_date = st.session_state["input_date"]
    selected_hour = int(st.session_state["input_hour"])
    day_of_week = int(pd.Timestamp(selected_date).day_of_week)

    row: dict[str, float] = {
        key: float(st.session_state[f"feat_{key}"]) for key in FEATURE_META
    }
    row["hour"] = float(selected_hour)
    row["day_of_week"] = float(day_of_week)

    df_row = pd.DataFrame([row])
    return df_row[feature_names]


def run_prediction(model: Any, feature_names: list[str]) -> None:
    """Run inference and store the resulting prediction and ordered feature DataFrame."""
    df_input = build_inference_dataframe(feature_names)
    pred_wh = float(model.predict(df_input)[0])
    st.session_state["prediction_wh"] = pred_wh
    st.session_state["last_input_df"] = df_input


def classify_load(wh: float) -> tuple[str, str, str]:
    """Classify predicted 10-minute energy consumption using dataset quartiles (Q1=50, Q3=100)."""
    if wh < 60.0:
        return (
            "Beban Rendah (< 60 Wh)",
            "status-low",
            "Di bawah median dataset (60 Wh per 10 menit), umum saat dini hari atau aktivitas minimal.",
        )
    if wh <= 120.0:
        return (
            "Beban Normal (60 - 120 Wh)",
            "status-normal",
            "Berada di sekitar rentang aktivitas rumah tangga harian.",
        )
    return (
        "Beban Tinggi (> 120 Wh)",
        "status-high",
        "Melampaui kuartil atas dataset (100 Wh), menandakan pemakaian peralatan berdaya besar.",
    )


def render_number_grid(keys: list[str], columns_count: int = 2) -> None:
    """Render labeled numeric inputs for a group of sensor features."""
    cols = st.columns(columns_count)
    for idx, key in enumerate(keys):
        label, unit, min_v, max_v, _ = FEATURE_META[key]
        with cols[idx % columns_count]:
            st.number_input(
                label=f"{label} ({unit})",
                min_value=float(min_v - 5.0),
                max_value=float(max_v + 10.0),
                step=0.1,
                format="%.2f",
                key=f"feat_{key}",
            )


def render_model_missing_error(err: Exception) -> None:
    """Render an actionable R-27 error state when model artifacts cannot be loaded."""
    st.error(
        "Model belum siap digunakan karena artefak dari Colab belum tersedia atau gagal dimuat."
    )
    st.markdown(
        f"""
        **Detail penyebab:** `{err}`

        **Langkah perbaikan:**
        1. Pastikan file `energy_model_uas.joblib` dan `feature_names_uas.joblib` diletakkan di folder yang sama dengan `app.py` (`{APP_DIR}`).
        2. Pastikan versi `scikit-learn` dan `numpy` di `requirements.txt` kompatibel dengan file `.joblib` dari Colab.
        3. Refresh halaman ini setelah file ditempatkan.
        """
    )


def main() -> None:
    inject_styles()
    init_state()

    st.markdown(
        """
        <div class="app-header">
            <h1 class="app-title">Prediksi Konsumsi Energi Peralatan Rumah Tangga</h1>
            <p class="app-subtitle">
                Deployment model Random Forest Regressor (200 trees, 27 fitur sensor &amp; waktu)
                untuk mengestimasi konsumsi energi <code>Appliances</code> dalam satuan Wh per 10 menit.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        model, feature_names = load_artifacts()
    except Exception as exc:
        render_model_missing_error(exc)
        return

    # Baris preset uji cepat untuk demo live presentasi
    st.subheader("Kasus Uji Cepat (Data Testing X_test)")
    st.caption(
        "Pilih salah satu sampel uji nyata dari split testing notebook Colab untuk mengisi seluruh 27 fitur dan langsung memprediksi."
    )

    p_col1, p_col2, p_col3, p_col4 = st.columns([1.2, 1.2, 1.2, 0.9])
    with p_col1:
        if st.button(PRESETS["dini_hari"]["label"], width="stretch"):
            apply_preset("dini_hari")
            with st.spinner("Menghitung prediksi energi..."):
                run_prediction(model, feature_names)
    with p_col2:
        if st.button(PRESETS["sore_normal"]["label"], width="stretch"):
            apply_preset("sore_normal")
            with st.spinner("Menghitung prediksi energi..."):
                run_prediction(model, feature_names)
    with p_col3:
        if st.button(PRESETS["puncak_siang"]["label"], width="stretch"):
            apply_preset("puncak_siang")
            with st.spinner("Menghitung prediksi energi..."):
                run_prediction(model, feature_names)
    with p_col4:
        if st.button("Reset Median", width="stretch"):
            apply_preset("reset_median")
            st.session_state["prediction_wh"] = None
            st.session_state["last_input_df"] = None

    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    with left_col:
        st.subheader("Parameter Input Model (27 Fitur)")

        t_col1, t_col2, t_col3 = st.columns([1.1, 1.0, 1.0])
        with t_col1:
            selected_date = st.date_input("Tanggal pengamatan", key="input_date")
        with t_col2:
            selected_hour = st.slider("Jam pengamatan (hour)", min_value=0, max_value=23, key="input_hour")
        with t_col3:
            day_idx = int(pd.Timestamp(selected_date).day_of_week)
            st.metric(
                label="Ekstraksi day_of_week",
                value=f"{day_idx} ({DAY_NAMES_ID[day_idx]})",
            )

        tab_weather, tab_rooms = st.tabs(
            ["Lampu & Cuaca Luar (7 Fitur)", "Sensor 9 Ruangan (18 Fitur)"]
        )
        with tab_weather:
            render_number_grid(WEATHER_KEYS, columns_count=2)

        with tab_rooms:
            for group_title, group_keys in ROOM_GROUPS:
                st.markdown(f"**{group_title}**")
                render_number_grid(group_keys, columns_count=2)

        st.write("")
        if st.button("Hitung Prediksi Energi", type="primary", width="stretch"):
            st.session_state["active_preset_name"] = "Input Manual / Kustom"
            st.session_state["actual_wh"] = None
            with st.spinner("Menjalankan preprocessing dan inferensi Random Forest..."):
                run_prediction(model, feature_names)

    with right_col:
        st.subheader("Hasil Prediksi")

        pred_wh = st.session_state.get("prediction_wh")
        if pred_wh is None:
            st.markdown(
                """
                <div class="surface-card">
                    <div class="focal-label">Belum ada prediksi dijalankan</div>
                    <p class="meta-row">
                        Klik salah satu tombol <strong>Uji 1 / Uji 2 / Uji 3</strong> di atas atau sesuaikan nilai sensor di panel kiri lalu tekan <strong>Hitung Prediksi Energi</strong>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            category_label, category_class, category_note = classify_load(pred_wh)
            preset_name = st.session_state.get("active_preset_name") or "Input Manual"
            actual_wh = st.session_state.get("actual_wh")

            actual_html = ""
            if actual_wh is not None:
                err_abs = abs(pred_wh - actual_wh)
                actual_html = (
                    f"<div class='meta-row' style='margin-top:0.5rem;'>"
                    f"<strong>Sumber uji:</strong> {preset_name}<br>"
                    f"<strong>Nilai aktual dataset:</strong> {actual_wh:.2f} Wh "
                    f"(selisih absolut: {err_abs:.2f} Wh)"
                    f"</div>"
                )
            else:
                actual_html = (
                    f"<div class='meta-row' style='margin-top:0.5rem;'>"
                    f"<strong>Sumber input:</strong> {preset_name}"
                    f"</div>"
                )

            st.markdown(
                f"""
                <div class="focal-card">
                    <div class="focal-label">Estimasi Konsumsi Energi Appliances</div>
                    <div class="focal-value">{pred_wh:.2f} Wh</div>
                    <span class="status-chip {category_class}">{category_label}</span>
                    <div class="meta-row">{category_note}</div>
                    {actual_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Grafik profil suhu ruangan vs suhu luar dari input aktif
            temp_keys = ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9", "T_out"]
            temp_df = pd.DataFrame(
                {
                    "Sensor": temp_keys,
                    "Suhu (°C)": [float(st.session_state[f"feat_{k}"]) for k in temp_keys],
                }
            )
            st.markdown("**Apakah suhu ruangan jauh lebih hangat dari luar (T_out)?**")
            temp_chart = (
                alt.Chart(temp_df)
                .mark_bar(color="#1B4332", cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Suhu (°C):Q", title="Suhu (°C)"),
                    y=alt.Y("Sensor:N", sort=temp_keys, title=None),
                    tooltip=["Sensor", alt.Tooltip("Suhu (°C):Q", format=".2f")],
                )
                .properties(height=230)
            )
            st.altair_chart(temp_chart, width="stretch")

        # Konteks fitur terpenting langsung dari model Random Forest yang dimuat
        if hasattr(model, "feature_importances_"):
            imp_df = (
                pd.DataFrame(
                    {
                        "Fitur": feature_names,
                        "Importance": model.feature_importances_,
                    }
                )
                .sort_values("Importance", ascending=False)
                .head(8)
            )
            with st.expander("8 Fitur Paling Berpengaruh pada Model"):
                imp_chart = (
                    alt.Chart(imp_df)
                    .mark_bar(color="#B45309", cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("Importance:Q", title="Skor Importance"),
                        y=alt.Y("Fitur:N", sort="-x", title=None),
                        tooltip=["Fitur", alt.Tooltip("Importance:Q", format=".4f")],
                    )
                    .properties(height=220)
                )
                st.altair_chart(imp_chart, width="stretch")

        with st.expander("Ringkasan Spesifikasi & Preprocessing Model"):
            st.markdown(
                """
                - **Algoritma**: `RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_leaf=1, random_state=42)`
                - **Evaluasi Testing Notebook (30% split)**: `R2 = 0.5461`, `MAE = 32.65 Wh`, `RMSE = 68.38 Wh`
                - **Preprocessing Inference**: Drop `rv1` & `rv2`, ekstrak `hour` dan `day_of_week` dari tanggal/jam, tanpa scaling/encoding, lalu urutkan 27 kolom sesuai `feature_names_uas.joblib`.
                """
            )
            if st.session_state.get("last_input_df") is not None:
                st.caption("Vektor 27 fitur yang dikirim ke `model.predict()`:")
                st.dataframe(st.session_state["last_input_df"], width="stretch")


if __name__ == "__main__":
    main()
