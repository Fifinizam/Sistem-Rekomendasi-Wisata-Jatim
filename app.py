
import streamlit as st
import pandas as pd
import pickle
import base64
import plotly.express as px
from PIL import Image


# =========================
# KONFIGURASI WEB
# =========================

st.set_page_config(
    page_title="Sistem Rekomendasi Wisata di Jawa Timur",
    page_icon="icon.png",
    layout="wide"
)


# =========================
# LOAD DATA MODEL
# =========================

data = pd.read_csv(
    "hasil_labeling_sentimen.csv"
)

model = pickle.load(
    open(
        "model_logistic_regression.pkl",
        "rb"
    )
)

tfidf = pickle.load(
    open(
        "tfidf_vectorizer.pkl",
        "rb"
    )
)


# =========================
# FUNCTION GAMBAR
# =========================

def gambar64(file):

    with open(file,"rb") as f:

        return base64.b64encode(
            f.read()
        ).decode()


background = gambar64(
    "background.jpg"
)


# =========================
# DATA TOP WISATA
# =========================


top_wisata = [

{
"nama":"Kawah Ijen",
"gambar":"kawah_ijen.jpg",
"kota":"Banyuwangi",
"rating":"4.9"
},

{
"nama":"Gunung Bromo",
"gambar":"bromo.jpg",
"kota":"Probolinggo",
"rating":"4.9"
},

{
"nama":"Air Terjun Tumpak Sewu",
"gambar":"tumpak_sewu.jpg",
"kota":"Lumajang",
"rating":"4.8"
},

{
"nama":"Pantai Balekambang",
"gambar":"balekambang.jpg",
"kota":"Malang",
"rating":"4.7"
},

{
"nama":"Jatim Park 2",
"gambar":"jatimpark2.jpg",
"kota":"Batu",
"rating":"4.7"
}

]



# =========================
# CSS
# =========================

st.markdown(
f"""

<style>


header,footer{{
visibility:hidden;
}}


.block-container{{
padding-top:20px;
}}


[data-testid="stSidebar"] {{

background:#ffffff;

}}



/* LOGIN BACKGROUND */

.login-bg {{

background:
linear-gradient(
rgba(0,0,0,0.15),
rgba(0,0,0,0.15)
),
url("data:image/jpg;base64,{background}");

background-size:cover;
background-position:center;

height:100vh;

}}



/* HERO DASHBOARD */


.hero {{

background:
linear-gradient(
rgba(255,255,255,.65),
rgba(255,255,255,.65)
),
url("data:image/jpg;base64,{background}");

background-size:cover;
background-position:center;

padding:50px;
height:260px;

border-radius:18px;

}}


.hero h1 {{

font-size:55px;
font-weight:900;

}}



.card {{

background:white;

padding:20px;

border-radius:15px;

box-shadow:
0 0 15px #ddd;

}}


</style>

""",
unsafe_allow_html=True
)







# =========================
# TANPA LOGIN
# =========================

st.session_state.login=True


# =========================
# DASHBOARD
# =========================


if st.session_state.login==True:


    st.sidebar.image(
        "icon.png",
        width=150
    )


    menu = st.sidebar.radio(
        "☰ MENU",
        [
        "🏠 Beranda",
        "⭐ Wisata Terbaik",
        "📊 Analisis Sentimen",
        "💬 Prediksi Sentimen",
        "ⓘ Tentang Sistem"
        ]
    )


    if st.sidebar.button(
        "↪ Keluar"
    ):


        st.session_state.login=False
        st.rerun()



# =========================
# BERANDA
# =========================


    if menu=="🏠 Beranda":




        cari=st.text_input(
            "🔍 Cari nama wisata / kota"
        )


        if cari:


            hasil=data[
                data.apply(
                    lambda x:
                    cari.lower() in str(x).lower(),
                    axis=1
                )
            ]


            hasil = hasil.drop_duplicates(
                subset=["Nama Wisata"]
            )


            hasil = hasil[
                ["Nama Wisata"]
            ].reset_index(
                drop=True
            )


            hasil.index = (
                hasil.index + 1
            )


            if len(hasil)>0:


                st.subheader(
                    "Hasil Pencarian Wisata"
                )


                st.table(
                    hasil
                )


            else:


                st.warning(
                    "Wisata tidak ditemukan"
                )



        st.markdown(
        """

        <div class="hero">

        <h1>Jelajah Wisata</h1>

        <h2>Jawa Timur</h2>

        <p>
        Temukan destinasi wisata terbaik
        berdasarkan ulasan pengunjung.
        </p>

        </div>

        """,
        unsafe_allow_html=True
        )


        c1,c2,c3=st.columns(3)


        with c1:

            if st.button(
                "⛰️ Total Wisata\n404 Tempat",
                use_container_width=True
            ):

                st.dataframe(
                data["Nama Wisata"]
                .drop_duplicates()
                )


        with c2:


            if st.button(
                f"💬 Total Ulasan\n{len(data)}",
                use_container_width=True
            ):


                st.dataframe(data)



        with c3:


            positif=data[
                data.sentiment=="positif"
            ]


            if st.button(
                f"👍 Sentimen Positif\n{len(positif)}",
                use_container_width=True
            ):

                st.dataframe(
                    positif
                )


        st.subheader(
            "⭐ Top 5 Wisata Terbaik"
        )


        kolom=st.columns(5)


        for i,w in enumerate(top_wisata):


            with kolom[i]:


                st.image(
                    w["gambar"],
                    use_container_width=True
                )


                st.write(w["nama"])

                st.write(
                    "⭐ "+w["rating"]
                )


                st.link_button(
                    "📍 Lihat Lokasi",
                    "https://google.com/maps/search/"+w["nama"]
                )


        # =========================
        # TENTANG + VISUALISASI DI BERANDA
        # =========================


        bawah1,bawah2 = st.columns(2)


        with bawah1:


            st.subheader(
                "Tentang Sistem"
            )


            k1,k2=st.columns(
                [1.5,1]
            )


            with k1:


                st.write(
                """
                Sistem Rekomendasi Wisata di Jawa Timur
                membantu pengguna menemukan destinasi
                wisata terbaik berdasarkan ulasan
                pengunjung.

                Sistem menggunakan metode:
                - TF-IDF
                - Logistic Regression
                """
                )


            with k2:


                st.image(
                    "tentang_sistem.jpg",
                    use_container_width=True
                )



        with bawah2:


            st.subheader(
                "Visualisasi Sentimen"
            )


            jumlah=data[
                "sentiment"
            ].value_counts()


            fig=px.pie(

                values=jumlah.values,

                names=jumlah.index

            )


            st.plotly_chart(
                fig,
                use_container_width=True
            )



    # =========================
    # WISATA TERBAIK
    # =========================


    elif menu=="⭐ Wisata Terbaik":


        st.title(
            "⭐ Rekomendasi Wisata Terbaik Jawa Timur"
        )


        for w in top_wisata:


            kiri,kanan=st.columns(
                [1,3]
            )


            with kiri:


                st.image(
                    w["gambar"],
                    use_container_width=True
                )


            with kanan:


                st.subheader(
                    w["nama"]
                )


                st.write(
                    "📍 Lokasi : "
                    + w["kota"]
                )


                st.write(
                    "⭐ Rating : "
                    + w["rating"]
                )


                st.write(
                """
                Destinasi wisata populer Jawa Timur
                yang direkomendasikan berdasarkan
                daya tarik dan ulasan wisatawan.
                """
                )


                st.link_button(
                    "📍 Buka Lokasi",
                    "https://google.com/maps/search/"+w["nama"]
                )



    # =========================
    # ANALISIS SENTIMEN
    # =========================


    elif menu=="📊 Analisis Sentimen":


        st.title(
            "📊 Analisis Sentimen Ulasan Wisata"
        )


        jumlah=data[
            "sentiment"
        ].value_counts()


        a,b,c=st.columns(3)


        with a:

            st.metric(
                "Positif",
                jumlah.get("positif",0)
            )


        with b:

            st.metric(
                "Netral",
                jumlah.get("netral",0)
            )


        with c:

            st.metric(
                "Negatif",
                jumlah.get("negatif",0)
            )



        kiri,kanan=st.columns(2)



        with kiri:


            fig=px.pie(

                values=jumlah.values,

                names=jumlah.index,

                title="Persentase Sentimen"

            )


            st.plotly_chart(
                fig,
                use_container_width=True
            )



        with kanan:


            fig2=px.bar(

                x=jumlah.index,

                y=jumlah.values,

                title="Jumlah Sentimen"

            )


            st.plotly_chart(
                fig2,
                use_container_width=True
            )



        st.subheader(
            "Data Hasil Labeling Sentimen"
        )


        st.dataframe(
            data
        )



    # =========================
    # PREDIKSI SENTIMEN
    # =========================


    elif menu=="💬 Prediksi Sentimen":


        st.title(
            "💬 Prediksi Sentimen Wisata"
        )


        st.write(
        """
        Masukkan ulasan wisata,
        sistem akan melakukan prediksi
        menggunakan model Logistic Regression.
        """
        )


        teks=st.text_area(
            "Masukkan ulasan"
        )


        if st.button(
            "Prediksi"
        ):


            pred=model.predict(

                tfidf.transform(
                    [teks]
                )

            )


            st.success(
                "Hasil Sentimen : "
                + pred[0]
            )



    # =========================
    # TENTANG SISTEM
    # =========================


    elif menu=="ⓘ Tentang Sistem":


        st.title(
            "ⓘ Sistem Rekomendasi Wisata di Jawa Timur"
        )


        kiri,kanan=st.columns(
            [1,1]
        )



        with kiri:


            st.write(
            """
            Sistem ini dibuat untuk memberikan
            rekomendasi wisata di Jawa Timur
            berdasarkan analisis ulasan pengunjung.


            Tahapan penelitian:

            1. Scraping Data Ulasan

            2. Preprocessing Data

            3. Labeling Sentimen

            4. Pembagian Data

            5. Ekstraksi Fitur TF-IDF

            6. Klasifikasi Logistic Regression

            7. Evaluasi Model

            8. Pengembangan Website

            9. Pengujian Sistem


            Tujuan sistem adalah membantu
            pengguna menentukan destinasi wisata.
            """
            )



        with kanan:


            st.image(
                "tentang_sistem.jpg",
                use_container_width=True
            )
