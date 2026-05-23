import matplotlib
matplotlib.use('Agg')  # WAJIB di Streamlit Cloud — tidak ada display GUI

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
import warnings
import io

warnings.filterwarnings('ignore')

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NYC Citi Bike Dashboard",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Color Palette ─────────────────────────────────────────────────────────────
PALETTE_MAIN  = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2', '#937860']
COLOR_BLUE    = '#4C72B0'
COLOR_ORANGE  = '#DD8452'
COLOR_GREEN   = '#55A868'
COLOR_RED     = '#C44E52'

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({
    'figure.dpi': 120,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
})

# ── Constants ─────────────────────────────────────────────────────────────────
TRIP_MIN       = 60
TRIP_MAX       = 86400
REFERENCE_YEAR = 2018
BY_MIN         = 1928
BY_MAX         = 2002
TOLERANCE      = 60

# ── Preprocessing ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_and_clean(uploaded_file):
    df_raw = pd.read_csv(uploaded_file)
    df = df_raw.copy()

    df['starttime'] = pd.to_datetime(df['starttime'], errors='coerce')
    df['stoptime']  = pd.to_datetime(df['stoptime'],  errors='coerce')
    df = df.dropna(subset=['starttime', 'stoptime'])

    invalid_time = df['stoptime'] <= df['starttime']
    df = df[~invalid_time]

    df = df[(df['tripduration'] >= TRIP_MIN) & (df['tripduration'] <= TRIP_MAX)].copy()
    df = df[(df['birth_year'] >= BY_MIN) & (df['birth_year'] <= BY_MAX)].copy()

    str_cols = ['usertype', 'gender', 'start_station_name', 'end_station_name']
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].str.strip().str.lower()

    df['duration_check_sec'] = (df['stoptime'] - df['starttime']).dt.total_seconds().round(0).astype(int)
    df['duration_diff']      = (df['tripduration'] - df['duration_check_sec']).abs()
    df.loc[df['duration_diff'] > TOLERANCE, 'tripduration'] = df.loc[df['duration_diff'] > TOLERANCE, 'duration_check_sec']
    df.drop(columns=['duration_check_sec', 'duration_diff'], inplace=True)

    # Feature Engineering
    df['start_year']         = df['starttime'].dt.year
    df['start_month']        = df['starttime'].dt.month
    df['start_month_name']   = df['starttime'].dt.strftime('%B')
    df['start_day']          = df['starttime'].dt.day
    df['start_weekday']      = df['starttime'].dt.dayofweek
    df['start_weekday_name'] = df['starttime'].dt.strftime('%A')
    df['start_hour']         = df['starttime'].dt.hour
    df['is_weekend']         = df['start_weekday'].isin([5, 6])

    def categorize_hour(h):
        if   h < 6:   return 'dini_hari'
        elif h < 12:  return 'pagi'
        elif h < 17:  return 'siang'
        elif h < 21:  return 'sore'
        else:         return 'malam'

    df['time_of_day']      = df['start_hour'].apply(categorize_hour)
    df['tripduration_min'] = (df['tripduration'] / 60).round(2)

    def categorize_duration(m):
        if   m < 5:   return 'sangat_pendek'
        elif m < 15:  return 'pendek'
        elif m < 30:  return 'sedang'
        elif m < 60:  return 'panjang'
        else:         return 'sangat_panjang'

    DURATION_ORDER = ['sangat_pendek', 'pendek', 'sedang', 'panjang', 'sangat_panjang']
    df['duration_category'] = pd.Categorical(
        df['tripduration_min'].apply(categorize_duration),
        categories=DURATION_ORDER, ordered=True
    )

    df['age'] = REFERENCE_YEAR - df['birth_year']

    def categorize_age(a):
        if   a < 25:  return 'remaja/dewasa_muda'
        elif a < 35:  return 'dewasa_25_34'
        elif a < 45:  return 'dewasa_35_44'
        elif a < 55:  return 'dewasa_45_54'
        elif a < 65:  return 'menengah_55_64'
        else:         return 'lansia_65+'

    df['age_group']    = df['age'].apply(categorize_age)
    df['is_round_trip'] = (df['start_station_name'] == df['end_station_name'])

    return df_raw, df


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/f/f7/Citi_Bike_logo.svg/250px-Citi_Bike_logo.svg.png", width=160)
st.sidebar.title("🚲 NYC Citi Bike")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file is None:
    st.title("🚲 NYC Citi Bike Trips — Dashboard")
    st.info(
        "**Selamat datang!** Upload file CSV dataset NYC Citi Bike di sidebar kiri untuk memulai analisis.\n\n"
        "Dataset berisi informasi perjalanan sepeda sewa di kota New York, termasuk durasi, "
        "stasiun keberangkatan/kedatangan, tipe pengguna, dan demografi."
    )
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset", "NYC Citi Bike Trips")
    col2.metric("Tahun Referensi", "2018")
    col3.metric("Analisis", "EDA + ML Clustering")
    st.stop()

# ── Load Data ─────────────────────────────────────────────────────────────────
with st.spinner("Memuat dan membersihkan data..."):
    df_raw, df = load_and_clean(uploaded_file)

# ── Sidebar filters ───────────────────────────────────────────────────────────
st.sidebar.markdown("### 🔽 Filter Data")

usertypes = sorted(df['usertype'].dropna().unique().tolist())
sel_usertype = st.sidebar.multiselect("Tipe Pengguna", usertypes, default=usertypes)

months = sorted(df['start_month'].unique().tolist())
month_names = df[['start_month','start_month_name']].drop_duplicates().sort_values('start_month')
month_map   = dict(zip(month_names['start_month'], month_names['start_month_name']))
sel_months  = st.sidebar.multiselect(
    "Bulan", options=months, default=months,
    format_func=lambda x: month_map.get(x, x)
)

genders = sorted(df['gender'].dropna().unique().tolist())
sel_gender = st.sidebar.multiselect("Gender", genders, default=genders)

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigasi",
    ["📊 Overview", "⏱️ Pola Waktu", "👥 Pengguna", "📍 Stasiun", "📈 Tren Musiman", "🤖 ML Clustering"]
)

# Apply filters
mask = (
    df['usertype'].isin(sel_usertype) &
    df['start_month'].isin(sel_months) &
    df['gender'].isin(sel_gender)
)
dff = df[mask].copy()

if dff.empty:
    st.warning("Tidak ada data yang cocok dengan filter yang dipilih.")
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# HELPER: matplotlib figure → streamlit
# ══════════════════════════════════════════════════════════════════════════════
def show_fig(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    st.image(buf, use_column_width=True)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.title("📊 Overview Dataset")

    # KPI
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Trip", f"{len(dff):,}")
    c2.metric("Median Durasi", f"{dff['tripduration_min'].median():.1f} mnt")
    c3.metric("Subscriber", f"{(dff['usertype']=='subscriber').sum():,}")
    c4.metric("Customer", f"{(dff['usertype']=='customer').sum():,}")
    c5.metric("Round Trip", f"{dff['is_round_trip'].sum():,}")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Distribusi Tipe Pengguna")
        ut_counts = dff['usertype'].value_counts()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie(ut_counts, labels=[x.capitalize() for x in ut_counts.index],
               colors=[COLOR_BLUE, COLOR_ORANGE], autopct='%1.1f%%',
               startangle=90, wedgeprops=dict(edgecolor='white', linewidth=2))
        ax.set_title("Proporsi Subscriber vs Customer")
        show_fig(fig)

    with col_b:
        st.subheader("Distribusi Gender")
        g_counts = dff['gender'].value_counts()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar([x.capitalize() for x in g_counts.index], g_counts.values,
               color=PALETTE_MAIN[:len(g_counts)], edgecolor='white', alpha=0.85)
        ax.set_ylabel("Jumlah Trip")
        ax.set_title("Distribusi Gender Pengguna")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f'{x/1000:.0f}k' if x >= 1000 else str(int(x))))
        show_fig(fig)

    st.markdown("---")
    st.subheader("Distribusi Kategori Durasi")
    dur_counts = dff['duration_category'].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(dur_counts.index, dur_counts.values,
           color=PALETTE_MAIN[:len(dur_counts)], edgecolor='white', alpha=0.85)
    ax.set_xlabel("Kategori Durasi")
    ax.set_ylabel("Jumlah Trip")
    ax.set_title("Distribusi Kategori Durasi Perjalanan")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f'{x/1000:.0f}k' if x >= 1000 else str(int(x))))
    show_fig(fig)

    st.markdown("---")
    st.subheader("📋 Statistik Deskriptif")
    st.dataframe(dff[['tripduration_min', 'age', 'start_hour']].describe().round(2),
                 use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — POLA WAKTU
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⏱️ Pola Waktu":
    st.title("⏱️ Pola Waktu Perjalanan")

    # Viz 1: Rush Hour
    st.subheader("Pola Rush-Hour: Jumlah Trip per Jam — Subscriber vs Customer")
    fig1, ax1 = plt.subplots(figsize=(12, 5))
    for ut, color in zip(['subscriber', 'customer'], [COLOR_BLUE, COLOR_ORANGE]):
        if ut not in dff['usertype'].values:
            continue
        data_ut = dff[dff['usertype'] == ut].groupby('start_hour').size().reset_index(name='n_trip')
        ax1.plot(data_ut['start_hour'], data_ut['n_trip'],
                 marker='o', ms=5, lw=2, color=color, label=ut.capitalize())
        ax1.fill_between(data_ut['start_hour'], data_ut['n_trip'], alpha=0.12, color=color)
    ax1.axvspan(7,  9,  alpha=0.08, color='grey',  label='Peak Pagi (07-09)')
    ax1.axvspan(17, 19, alpha=0.08, color='green', label='Peak Sore (17-19)')
    ax1.set_xlabel('Jam')
    ax1.set_ylabel('Jumlah Trip')
    ax1.set_xticks(range(0, 24))
    ax1.legend()
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f'{x/1000:.0f}k' if x >= 1000 else str(int(x))))
    show_fig(fig1)

    st.info(
        "**Interpretasi:** Subscriber mendominasi jam peak pagi (07:00–09:00) dan sore (17:00-19:00), "
        "membuktikan bahwa pengguna berlangganan adalah komuter harian. Customer memiliki distribusi "
        "lebih merata sepanjang hari — mengindikasikan penggunaan rekreasi."
    )

    st.markdown("---")

    # Viz 3: Heatmap Weekday vs Weekend
    st.subheader("Heatmap Volume Trip: Hari × Jam — Weekday vs Weekend")
    fig3, axes3 = plt.subplots(1, 2, figsize=(16, 5))
    DAY_WD = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    DAY_WE = ['Saturday', 'Sunday']
    for ax, days, label in zip(axes3, [DAY_WD, DAY_WE], ['Weekday', 'Weekend']):
        sub = dff[dff['start_weekday_name'].isin(days)]
        if sub.empty:
            ax.set_title(f'{label} (tidak ada data)')
            continue
        hm = (sub.groupby(['start_weekday_name', 'start_hour'])
                 .size().unstack(fill_value=0)
                 .reindex([d for d in days if d in sub['start_weekday_name'].unique()]))
        if hm.empty:
            continue
        sns.heatmap(hm, ax=ax, cmap='Blues', linewidths=0.3,
                    cbar_kws={'label': 'Jumlah Trip'}, fmt='')
        ax.set_title(label, fontsize=11)
        ax.set_xlabel('Jam')
        ax.set_ylabel('Hari')
        ax.set_xticklabels(range(0, 24), fontsize=7)
    show_fig(fig3)

    st.info(
        "**Interpretasi:** Weekday menunjukkan dua 'titik panas' di jam 08:00 dan 17:00-18:00 "
        "(pola komuter). Weekend lebih merata (10:00-18:00) mencerminkan aktivitas santai/rekreasi."
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — PENGGUNA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "👥 Pengguna":
    st.title("👥 Analisis Pengguna")

    # Viz 2: Distribusi Durasi Subscriber vs Customer
    st.subheader("Distribusi Durasi Perjalanan: Subscriber vs Customer")
    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
    for i, (ut, color) in enumerate(zip(['subscriber', 'customer'], [COLOR_BLUE, COLOR_ORANGE])):
        data_ut = dff[dff['usertype'] == ut]['tripduration_min']
        if data_ut.empty:
            axes2[i].set_title(f'{ut.capitalize()} (tidak ada data)')
            continue
        axes2[i].hist(data_ut, bins=40, color=color, edgecolor='white', alpha=0.85)
        axes2[i].axvline(data_ut.median(), color=COLOR_RED, lw=2, linestyle='--',
                         label=f'Median={data_ut.median():.1f} mnt')
        axes2[i].axvline(data_ut.mean(), color='green', lw=1.5, linestyle=':',
                         label=f'Mean={data_ut.mean():.1f} mnt')
        axes2[i].set_title(ut.capitalize(), fontsize=11)
        axes2[i].set_xlabel('Durasi (menit)')
        axes2[i].set_ylabel('Frekuensi')
        axes2[i].set_xlim(0, 60)
        axes2[i].legend(fontsize=9)
    show_fig(fig2)

    # Mann-Whitney Test
    dur_sub = dff[dff['usertype'] == 'subscriber']['tripduration_min']
    dur_cus = dff[dff['usertype'] == 'customer']['tripduration_min']
    if len(dur_sub) > 1 and len(dur_cus) > 1:
        stat_mw, p_mw = stats.mannwhitneyu(dur_sub, dur_cus, alternative='two-sided')
        col1, col2 = st.columns(2)
        col1.metric("Subscriber – Median Durasi", f"{dur_sub.median():.2f} mnt")
        col2.metric("Customer – Median Durasi",   f"{dur_cus.median():.2f} mnt")
        if p_mw < 0.05:
            st.success(f"✅ Mann-Whitney U Test: **SIGNIFIKAN** (p={p_mw:.6f}) — perbedaan durasi bermakna secara statistik.")
        else:
            st.warning(f"⚠️ Mann-Whitney U Test: **Tidak Signifikan** (p={p_mw:.6f})")

    st.markdown("---")

    # Viz 4: Median Durasi per Kelompok Usia & Gender
    st.subheader("Median Durasi Perjalanan per Kelompok Usia & Gender")
    age_gender_dur = (dff[dff['gender'].isin(['male', 'female'])]
                        .groupby(['age_group', 'gender'])['tripduration_min']
                        .median().unstack())
    age_order_plot = ['remaja/dewasa_muda', 'dewasa_25_34', 'dewasa_35_44',
                      'dewasa_45_54', 'menengah_55_64', 'lansia_65+']
    age_gender_dur = age_gender_dur.reindex(
        [a for a in age_order_plot if a in age_gender_dur.index])

    if not age_gender_dur.empty:
        fig4, ax4 = plt.subplots(figsize=(12, 6))
        x_pos = np.arange(len(age_gender_dur))
        width = 0.35
        for j, (gender, color) in enumerate(zip(['male', 'female'], [COLOR_BLUE, COLOR_ORANGE])):
            if gender not in age_gender_dur.columns:
                continue
            vals = age_gender_dur[gender].fillna(0)
            bars = ax4.bar(x_pos + (j - 0.5) * width, vals,
                           width, color=color, label=gender.capitalize(),
                           edgecolor='white', alpha=0.85)
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax4.text(bar.get_x() + bar.get_width()/2, h + 0.3,
                             f'{h:.1f}', ha='center', va='bottom', fontsize=7)
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(age_gender_dur.index, rotation=25, ha='right', fontsize=9)
        ax4.set_ylabel('Durasi Median (menit)')
        ax4.set_title('Median Durasi Perjalanan per Kelompok Usia & Gender')
        ax4.legend()
        show_fig(fig4)

    st.info(
        "**Interpretasi:** Durasi perjalanan cenderung meningkat seiring usia. "
        "Pengguna lansia (65+) justru bersepeda lebih lama — mengindikasikan penggunaan rekreasi. "
        "Perempuan secara konsisten menunjukkan durasi sedikit lebih panjang di hampir semua kelompok usia."
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — STASIUN
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📍 Stasiun":
    st.title("📍 Analisis Stasiun")

    n_top = st.slider("Tampilkan Top N Stasiun", min_value=5, max_value=20, value=10)

    fig5, axes5 = plt.subplots(1, 2, figsize=(16, 7))
    fig5.suptitle(f'Top {n_top} Stasiun: Volume Keberangkatan vs Kedatangan',
                  fontsize=13, fontweight='bold')

    for ax, col, label, color in zip(
        axes5,
        ['start_station_name', 'end_station_name'],
        ['Keberangkatan', 'Kedatangan'],
        [COLOR_BLUE, COLOR_ORANGE]
    ):
        if col not in dff.columns:
            continue
        top_st = (dff[col].value_counts().head(n_top).reset_index()
                    .rename(columns={col: 'station', 'count': 'n_trip'}))
        ax.barh(top_st['station'][::-1], top_st['n_trip'][::-1],
                color=color, edgecolor='white', alpha=0.85)
        ax.set_title(f'Top {n_top} Stasiun {label}', fontsize=11)
        ax.set_xlabel('Jumlah Trip')
        ax.tick_params(axis='y', labelsize=8)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f'{x/1000:.0f}k' if x >= 1000 else str(int(x))))
        for bar in ax.patches:
            ax.text(bar.get_width() + 50, bar.get_y() + bar.get_height()/2,
                    f'{bar.get_width()/1000:.1f}k', va='center', fontsize=7)
    show_fig(fig5)

    st.info(
        "**Interpretasi:** Stasiun dengan volume tinggi umumnya berada di pusat bisnis dan stasiun transit utama. "
        "Ketidakseimbangan keberangkatan vs kedatangan menjadi sinyal utama kebutuhan *rebalancing* armada."
    )

    st.markdown("---")
    st.subheader("🔗 Analisis Round-Trip per Usertype")
    agg_rt = (dff.groupby('usertype')
                 .agg(n_trip=('is_round_trip', 'count'), n_roundtrip=('is_round_trip', 'sum')))
    agg_rt['pct_roundtrip'] = (agg_rt['n_roundtrip'] / agg_rt['n_trip'] * 100).round(1)
    st.dataframe(agg_rt, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — TREN MUSIMAN
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Tren Musiman":
    st.title("📈 Tren Musiman")

    trend_monthly = (dff.groupby(['start_month', 'start_month_name'])
                        .agg(n_trip=('tripduration_min', 'count'),
                             median_durasi=('tripduration_min', 'median'),
                             mean_durasi=('tripduration_min', 'mean'))
                        .reset_index()
                        .sort_values('start_month'))
    trend_monthly['rolling_3m'] = trend_monthly['n_trip'].rolling(window=3, center=True).mean().round(0)

    if trend_monthly.empty:
        st.warning("Tidak ada data untuk ditampilkan.")
    else:
        fig6, ax6a = plt.subplots(figsize=(12, 6))
        color_bars = [PALETTE_MAIN[i % len(PALETTE_MAIN)] for i in range(len(trend_monthly))]
        bars6 = ax6a.bar(trend_monthly['start_month_name'], trend_monthly['n_trip'],
                         color=color_bars, edgecolor='white', alpha=0.85)
        ax6b = ax6a.twinx()
        ax6b.plot(trend_monthly['start_month_name'], trend_monthly['median_durasi'],
                  color=COLOR_RED, marker='D', lw=2, ms=7, label='Median Durasi (mnt)')
        ax6b.set_ylabel('Median Durasi (menit)', color=COLOR_RED, fontsize=10)
        ax6b.tick_params(axis='y', labelcolor=COLOR_RED)
        ax6a.set_title('Pola Musiman: Volume Trip & Durasi Median per Bulan',
                       fontsize=13, fontweight='bold')
        ax6a.set_xlabel('Bulan')
        ax6a.set_ylabel('Jumlah Trip')
        ax6a.tick_params(axis='x', rotation=30)
        ax6a.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f'{x/1000:.0f}k' if x >= 1000 else str(int(x))))
        for bar in bars6:
            ax6a.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                      f'{bar.get_height()/1000:.1f}k', ha='center', va='bottom', fontsize=7)
        ax6b.legend(loc='upper left', fontsize=9)
        show_fig(fig6)

        peak_row = trend_monthly.loc[trend_monthly['n_trip'].idxmax()]
        low_row  = trend_monthly.loc[trend_monthly['n_trip'].idxmin()]

        col1, col2, col3 = st.columns(3)
        col1.metric("📈 Bulan Puncak", peak_row['start_month_name'], f"{peak_row['n_trip']:,} trip")
        col2.metric("📉 Bulan Terendah", low_row['start_month_name'], f"{low_row['n_trip']:,} trip")
        col3.metric("Rasio Puncak/Terendah",
                    f"{peak_row['n_trip']/low_row['n_trip']:.1f}x")

        st.info(
            "**Interpretasi:** Pola musiman yang kuat — penggunaan meningkat di musim semi/panas "
            "dan menurun di musim dingin. Durasi median cenderung lebih panjang di bulan dengan "
            "volume rendah (musim dingin), karena yang bersepeda di cuaca buruk adalah pengguna *dedicated*."
        )

        st.markdown("---")
        st.subheader("📊 Tabel Tren Bulanan")
        st.dataframe(
            trend_monthly[['start_month_name', 'n_trip', 'median_durasi', 'mean_durasi', 'rolling_3m']]
            .rename(columns={
                'start_month_name': 'Bulan',
                'n_trip': 'Jumlah Trip',
                'median_durasi': 'Median Durasi (mnt)',
                'mean_durasi': 'Mean Durasi (mnt)',
                'rolling_3m': 'Rolling 3-Bulan'
            }),
            use_container_width=True
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — ML CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 ML Clustering":
    st.title("🤖 Segmentasi Pengguna — K-Means Clustering")

    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    features    = ['tripduration_min', 'age', 'start_hour', 'start_weekday']
    df_ml       = dff[features].dropna().copy()
    SAMPLE_SIZE = min(30000, len(df_ml))

    if len(df_ml) < 100:
        st.warning("Data terlalu sedikit untuk clustering. Longgarkan filter di sidebar.")
    else:
        st.markdown(f"**Sample digunakan:** {SAMPLE_SIZE:,} dari {len(df_ml):,} baris")
        df_sample   = df_ml.sample(n=SAMPLE_SIZE, random_state=42)
        scaler      = StandardScaler()
        X_scaled    = scaler.fit_transform(df_sample)

        k_range       = range(2, 7)
        inertia_list  = []
        sil_list      = []

        with st.spinner("Menghitung Elbow Method & Silhouette Score..."):
            for k in k_range:
                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                km.fit(X_scaled)
                inertia_list.append(km.inertia_)
                sil_list.append(silhouette_score(X_scaled, km.labels_,
                                                  sample_size=3000, random_state=42))

        best_k = list(k_range)[sil_list.index(max(sil_list))]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Elbow Method")
            fig_e, ax_e = plt.subplots(figsize=(6, 4))
            ax_e.plot(list(k_range), inertia_list, marker='o', color=COLOR_BLUE, lw=2)
            ax_e.axvline(best_k, color=COLOR_RED, linestyle='--', label=f'Optimal k={best_k}')
            ax_e.set_xlabel('Jumlah Cluster (k)')
            ax_e.set_ylabel('Inertia')
            ax_e.set_title('Elbow Method')
            ax_e.legend()
            show_fig(fig_e)

        with col2:
            st.subheader("Silhouette Score")
            fig_s, ax_s = plt.subplots(figsize=(6, 4))
            ax_s.plot(list(k_range), sil_list, marker='D', color=COLOR_ORANGE, lw=2)
            ax_s.axvline(best_k, color=COLOR_RED, linestyle='--', label=f'Optimal k={best_k}')
            ax_s.set_xlabel('Jumlah Cluster (k)')
            ax_s.set_ylabel('Silhouette Score')
            ax_s.set_title('Silhouette Score per k')
            ax_s.legend()
            show_fig(fig_s)

        st.success(f"✅ Jumlah cluster optimal: **k = {best_k}** (Silhouette = {max(sil_list):.4f})")

        # Final clustering
        km_final       = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        df_sample      = df_sample.copy()
        df_sample['cluster'] = km_final.fit_predict(X_scaled)

        st.markdown("---")
        st.subheader("Profil Cluster")
        cluster_profile = (df_sample.groupby('cluster')[features]
                                    .agg(['mean', 'median']).round(2))
        st.dataframe(cluster_profile, use_container_width=True)

        st.markdown("---")
        st.subheader("Scatter: Jam vs Durasi (per Cluster)")
        palette_cl = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']
        fig_cl, axes_cl = plt.subplots(1, 2, figsize=(13, 5))
        fig_cl.suptitle(f'K-Means Clustering: Segmentasi Pengguna (k={best_k})',
                        fontsize=13, fontweight='bold')

        for cl in sorted(df_sample['cluster'].unique()):
            mask_cl = df_sample['cluster'] == cl
            axes_cl[0].scatter(df_sample.loc[mask_cl, 'start_hour'],
                               df_sample.loc[mask_cl, 'tripduration_min'],
                               c=palette_cl[cl % len(palette_cl)],
                               alpha=0.3, s=8, label=f'Cluster {cl}')
        axes_cl[0].set_title('Cluster: Jam vs Durasi')
        axes_cl[0].set_xlabel('Jam Keberangkatan')
        axes_cl[0].set_ylabel('Durasi (menit)')
        axes_cl[0].legend(markerscale=3, fontsize=8)
        axes_cl[0].set_ylim(0, 80)

        for cl in sorted(df_sample['cluster'].unique()):
            mask_cl = df_sample['cluster'] == cl
            axes_cl[1].scatter(df_sample.loc[mask_cl, 'age'],
                               df_sample.loc[mask_cl, 'tripduration_min'],
                               c=palette_cl[cl % len(palette_cl)],
                               alpha=0.3, s=8, label=f'Cluster {cl}')
        axes_cl[1].set_title('Cluster: Usia vs Durasi')
        axes_cl[1].set_xlabel('Usia (tahun)')
        axes_cl[1].set_ylabel('Durasi (menit)')
        axes_cl[1].legend(markerscale=3, fontsize=8)
        axes_cl[1].set_ylim(0, 80)

        show_fig(fig_cl)

        st.info(
            f"**Interpretasi:** K-Means mengidentifikasi **{best_k} segmen pengguna** berdasarkan "
            "durasi, usia, jam keberangkatan, dan hari penggunaan. Setiap cluster merepresentasikan "
            "pola perilaku unik yang dapat dijadikan dasar strategi pemasaran dan operasional."
        )
