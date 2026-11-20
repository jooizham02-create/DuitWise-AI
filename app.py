import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="DuitWise AI - Matematik Tingkatan 4",
    page_icon="💰",
    layout="wide"
)

# ==========================================
# 2. MODEL AI: PENGELASAN PERBELANJAAN (NLP)
# ==========================================
@st.cache_resource
def train_ai_model():
    training_data = [
        ("tambang bas sekolah", "Perbelanjaan Tetap (Keperluan)"),
        ("van sekolah bulanan", "Perbelanjaan Tetap (Keperluan)"),
        ("yuran tuisyen matematik", "Perbelanjaan Tetap (Keperluan)"),
        ("buku latihan dan alat tulis", "Perbelanjaan Tetap (Keperluan)"),
        ("makan tengah hari di kantin", "Perbelanjaan Tetap (Keperluan)"),
        ("nasi lemak sarapan pagi", "Perbelanjaan Tetap (Keperluan)"),
        ("topup internet untuk belajar", "Perbelanjaan Tetap (Keperluan)"),
        ("derma tabung kelas", "Perbelanjaan Tetap (Keperluan)"),
        ("kertas kajang dan pen", "Perbelanjaan Tetap (Keperluan)"),
        ("air mineral sekolah", "Perbelanjaan Tetap (Keperluan)"),
        ("tambang grab ke sekolah", "Perbelanjaan Tetap (Keperluan)"),
        ("buku rujukan spm", "Perbelanjaan Tetap (Keperluan)"),
        ("beli boba tealive", "Perbelanjaan Tidak Tetap (Kehendak)"),
        ("air kopi zus coffee", "Perbelanjaan Tidak Tetap (Kehendak)"),
        ("shopping baju shopee", "Perbelanjaan Tidak Tetap (Kehendak)"),
        ("topup game mobile legends", "Perbelanjaan Tidak Tetap (Kehendak)"),
        ("tengok wayang dengan kawan", "Perbelanjaan Tidak Tetap (Kehendak)"),
        ("beli snek keropok dan coklat", "Perbelanjaan Tidak Tetap (Kehendak)"),
        ("casing telefon baru", "Perbelanjaan Tidak Tetap (Kehendak)"),
        ("beli album kpop", "Perbelanjaan Tidak Tetap (Kehendak)"),
        ("makan fast food mcd kfc", "Perbelanjaan Tidak Tetap (Kehendak)"),
        ("beli lip tint makeup", "Perbelanjaan Tidak Tetap (Kehendak)"),
        ("aiskrim mixue", "Perbelanjaan Tidak Tetap (Kehendak)"),
        ("hadiah hari jadi kawan", "Perbelanjaan Tidak Tetap (Kehendak)")
    ]

    texts = [item[0] for item in training_data]
    labels = [item[1] for item in training_data]

    model = make_pipeline(TfidfVectorizer(), MultinomialNB())
    model.fit(texts, labels)
    return model

ai_classifier = train_ai_model()

if "expenses" not in st.session_state:
    st.session_state.expenses = [
        {"Item": "Tambang bas sekolah", "Jumlah (RM)": 15.00, "Kategori AI": "Perbelanjaan Tetap (Keperluan)", "Keyakinan AI (%)": 88.5},
        {"Item": "Makan di kantin", "Jumlah (RM)": 20.00, "Kategori AI": "Perbelanjaan Tetap (Keperluan)", "Keyakinan AI (%)": 85.2},
        {"Item": "Beli boba tealive", "Jumlah (RM)": 12.50, "Kategori AI": "Perbelanjaan Tidak Tetap (Kehendak)", "Keyakinan AI (%)": 91.0},
    ]

# ==========================================
# 3. ANTARA MUKA PENGGUNA (UI)
# ==========================================
st.title("💰 DuitWise AI: Perancang Kewangan Pintar Pelajar")
st.markdown("**Topik Matematik Tingkatan 4:** Matematik Pengguna — Pengurusan Kewangan *(Konsep SMART & Aliran Tunai)*")
st.divider()

with st.sidebar:
    st.header("1️⃣ Tetapan Pendapatan & Matlamat SMART")
    tempoh = st.selectbox("Tempoh Pelan Kewangan:", ["Mingguan", "Bulanan"])
    pendapatan = st.number_input(f"Jumlah Duit Saku / Pendapatan {tempoh} (RM):", min_value=0.0, value=60.0, step=5.0)
    
    st.subheader("🎯 Matlamat Kewangan (SMART)")
    nama_matlamat = st.text_input("Apa yang anda ingin beli/simpan?", value="Beli Kasut Sukan / Fon Telinga")
    harga_matlamat = st.number_input("Harga Sasaran (RM):", min_value=10.0, value=120.0, step=10.0)
    tempoh_sasaran = st.number_input(f"Tempoh Sasaran (Bilangan {tempoh.lower()}):", min_value=1, value=6, step=1)

    simpanan_diperlukan = harga_matlamat / tempoh_sasaran
    st.info(f"💡 Anda perlu menyimpan **RM {simpanan_diperlukan:.2f}** setiap {tempoh.lower()} untuk mencapai matlamat ini.")

col1, col2 = st.columns([1, 1.2])

with col1:
    st.subheader("2️⃣ Rekod Perbelanjaan (Dikuasakan AI)")
    st.caption("Taip perbelanjaan anda dalam bahasa harian. AI akan mengelaskannya secara automatik.")

    with st.form("borang_belanja", clear_on_submit=True):
        item_input = st.text_input("Nama Perbelanjaan (cth: 'beli aiskrim mixue', 'buku latihan'):")
        harga_input = st.number_input("Jumlah (RM):", min_value=0.10, value=5.00, step=0.50)
        submitted = st.form_submit_button("Tambah & Analisis dengan AI")

        if submitted and item_input.strip() != "":
            kategori_ramalan = ai_classifier.predict([item_input.lower()])[0]
            kebarangkalian = max(ai_classifier.predict_proba([item_input.lower()])[0]) * 100

            st.session_state.expenses.append({
                "Item": item_input,
                "Jumlah (RM)": round(harga_input, 2),
                "Kategori AI": kategori_ramalan,
                "Keyakinan AI (%)": round(kebarangkalian, 1)
            })
            st.success(f"AI mengelaskan **'{item_input}'** sebagai **{kategori_ramalan}** ({kebarangkalian:.1f}% keyakinan).")

    df = pd.DataFrame(st.session_state.expenses)
    st.dataframe(df, use_container_width=True)

    if st.button("Padam Semua Rekod"):
        st.session_state.expenses = []
        st.rerun()

with col2:
    st.subheader("3️⃣ Pengiraan Matematik Tingkatan 4 (Aliran Tunai)")

    if len(st.session_state.expenses) > 0:
        df = pd.DataFrame(st.session_state.expenses)
        belanja_tetap = df[df["Kategori AI"] == "Perbelanjaan Tetap (Keperluan)"]["Jumlah (RM)"].sum()
        belanja_tidak_tetap = df[df["Kategori AI"] == "Perbelanjaan Tidak Tetap (Kehendak)"]["Jumlah (RM)"].sum()
    else:
        belanja_tetap = 0.0
        belanja_tidak_tetap = 0.0

    jumlah_belanja = belanja_tetap + belanja_tidak_tetap
    aliran_tunai = pendapatan - jumlah_belanja

    m1, m2, m3 = st.columns(3)
    m1.metric("Jumlah Pendapatan", f"RM {pendapatan:.2f}")
    m2.metric("Jumlah Perbelanjaan", f"RM {jumlah_belanja:.2f}")
    m3.metric(
        "Aliran Tunai", 
        f"RM {aliran_tunai:.2f}",
        delta="Lebihan (Surplus)" if aliran_tunai >= 0 else "Defisit (Kurangan)",
        delta_color="normal" if aliran_tunai >= 0 else "inverse"
    )

    with st.expander("📐 Lihat Langkah Pengiraan Matematik (Formula Buku Teks)", expanded=True):
        st.latex(r"\text{Aliran Tunai} = \text{Jumlah Pendapatan} - (\text{Perbelanjaan Tetap} + \text{Perbelanjaan Tidak Tetap})")
        st.write(f"= RM {pendapatan:.2f} - (RM {belanja_tetap:.2f} + RM {belanja_tidak_tetap:.2f})")
        st.write(f"= RM {pendapatan:.2f} - RM {jumlah_belanja:.2f}")
        st.write(f"**= RM {aliran_tunai:.2f}**")

    st.subheader("4️⃣ Analisis Matlamat SMART & Cadangan AI")
    if aliran_tunai >= simpanan_diperlukan:
        st.success(f"✅ **TAHNIAH! Matlamat SMART Anda Realistik (Achievable).**\n\n"
                   f"Lebihan tunai anda (**RM {aliran_tunai:.2f}**) mencukupi untuk menampung simpanan sasaran (**RM {simpanan_diperlukan:.2f}/{tempoh.lower()}**) "
                   f"bagi mendapatkan **{nama_matlamat}** dalam masa {tempoh_sasaran} {tempoh.lower()}.")
    elif aliran_tunai > 0:
        kurang = simpanan_diperlukan - aliran_tunai
        st.warning(f"⚠️ **Lebihan Positif, Tetapi Belum Cukup untuk Matlamat SMART.**\n\n"
                   f"Anda mengalami lebihan tunai sebanyak **RM {aliran_tunai:.2f}**, tetapi masih kurang **RM {kurang:.2f}** lagi untuk mencapai "
                   f"sasaran simpanan **RM {simpanan_diperlukan:.2f}/{tempoh.lower()}**.\n\n"
                   f"💡 **Cadangan AI:** Kurangkan *Perbelanjaan Tidak Tetap (Kehendak)* anda sebanyak **RM {kurang:.2f}** (sekarang RM {belanja_tidak_tetap:.2f}).")
    else:
        st.error(f"🚨 **AMARAN DEFISIT! Matlamat SMART Tidak Dapat Dicapai.**\n\n"
                 f"Perbelanjaan anda melebihi pendapatan sebanyak **RM {abs(aliran_tunai):.2f}**.\n\n"
                 f"💡 **Cadangan AI:** Hentikan sementara *Perbelanjaan Tidak Tetap* bernilai **RM {belanja_tidak_tetap:.2f}** untuk memulihkan aliran tunai anda.")
