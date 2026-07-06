import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog
import pandas as pd

# 1. Konfigurasi Halaman Web
st.set_page_config(page_title="ProCalc - Program Linear Dinamis", page_icon="🎯", layout="wide")

# 2. Judul dan Deskripsi
st.title("🎯 Kalkulator Program Linear Multi-Kendala")
st.markdown("Selesaikan masalah optimasi dua variabel dengan **Metode Grafik** dan **Simpleks (Big-M)** lengkap dengan detail elemen pivot.")
st.markdown("---")

# 3. Membagi Layar: Kiri untuk Input, Kanan untuk Hasil
kolom_input, kolom_hasil = st.columns([1.3, 2])

with kolom_input:
    st.header("📝 Panel Input Soal")
    
    with st.container(border=True):
        st.subheader("1. Fungsi Tujuan")
        jenis_tujuan = st.radio("Pilih target optimasi:", ["Maksimalkan", "Minimalkan"], horizontal=True)
        
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            c1 = st.number_input("Nilai c1 (x)", value=2, step=1) # Menggunakan bilangan bulat
        with col_c2:
            c2 = st.number_input("Nilai c2 (y)", value=5, step=1) # Menggunakan bilangan bulat
            
    with st.container(border=True):
        st.subheader("2. Fungsi Kendala Dinamis")
        
        num_kendala = st.number_input("Tentukan Jumlah Kendala:", min_value=1, max_value=6, value=2, step=1)
        st.divider()
        
        kendala_data = []
        for i in range(int(num_kendala)):
            st.markdown(f"**Kendala {i+1}**")
            col_a1, col_a2, col_t, col_b = st.columns([1.5, 1.5, 1.2, 1.5])
            
            def_x = 3 if i == 0 else 1
            def_y = 1 if i == 0 else 2
            def_b = 9 if i == 0 else 8
            
            val_x = col_a1.number_input(f"x (a{i+1}1)", value=int(def_x), step=1, key=f"x_{i}")
            val_y = col_a2.number_input(f"y (a{i+1}2)", value=int(def_y), step=1, key=f"y_{i}")
            tanda = col_t.selectbox("Tanda", ["<=", ">="], index=1, key=f"tanda_{i}")
            val_b = col_b.number_input(f"Hasil (b{i+1})", value=int(def_b), step=1, key=f"b_{i}")
            
            kendala_data.append({'x': val_x, 'y': val_y, 'tanda': tanda, 'b': val_b})
            if i < int(num_kendala) - 1:
                st.write("")

    tombol_hitung = st.button("🚀 HITUNG SOLUSI", type="primary", use_container_width=True)

with kolom_hasil:
    if tombol_hitung:
        st.header("📊 Hasil Analisis")
        
        c = [-c1, -c2] if jenis_tujuan == "Maksimalkan" else [c1, c2]
        A_ub = []
        b_ub = []
        
        for k in kendala_data:
            if k['tanda'] == '<=':
                A_ub.append([k['x'], k['y']])
                b_ub.append(k['b'])
            else:
                A_ub.append([-k['x'], -k['y']])
                b_ub.append(-k['b'])
                
        hasil = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None), (0, None)], method='highs')
        
        if hasil.success:
            x_opt, y_opt = hasil.x[0], hasil.x[1]
            z_opt = -hasil.fun if jenis_tujuan == "Maksimalkan" else hasil.fun
            
            st.success("✨ Solusi Optimal Berhasil Ditemukan!")
            col_res1, col_res2, col_res3 = st.columns(3)
            with st.container(border=True):
                col_res1.metric(label="Titik X Optimal", value=round(x_opt, 2))
            with st.container(border=True):
                col_res2.metric(label="Titik Y Optimal", value=round(y_opt, 2))
            with st.container(border=True):
                col_res3.metric(label=f"Nilai Z ({jenis_tujuan})", value=round(z_opt, 2))
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            tab_grafik, tab_tabel = st.tabs(["📈 Visualisasi Grafik", "📋 Tabel Iterasi Simpleks"])
            
            with tab_grafik:
                st.subheader("Daerah Penyelesaian (Feasible Region)")
                fig, ax = plt.subplots(figsize=(5, 4)) 
                
                intercepts_x = [k['b']/k['x'] for k in kendala_data if k['x'] > 0]
                intercepts_y = [k['b']/k['y'] for k in kendala_data if k['y'] > 0]
                max_x_grafik = max(intercepts_x + [x_opt, 5]) + 5
                max_y_grafik = max(intercepts_y + [y_opt, 5]) + 5
                
                x_garis = np.linspace(0, max_x_grafik, 400)
                colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
                
                for idx, k in enumerate(kendala_data):
                    color = colors[idx % len(colors)]
                    if k['y'] != 0:
                        y_garis = (k['b'] - k['x'] * x_garis) / k['y']
                        ax.plot(x_garis, y_garis, label=f"{k['x']}x + {k['y']}y {k['tanda']} {k['b']}", color=color, linewidth=2)
                    else:
                        ax.axvline(k['b']/k['x'], label=f"{k['x']}x {k['tanda']} {k['b']}", color=color, linewidth=2)
                
                xi = np.linspace(0, max_x_grafik, 800)
                yi = np.linspace(0, max_y_grafik, 800)
                X, Y = np.meshgrid(xi, yi)
                daerah_penyelesaian = np.ones_like(X, dtype=bool)
                
                for k in kendala_data:
                    if k['tanda'] == '<=':
                        kond = (k['x'] * X + k['y'] * Y <= k['b'])
                    else:
                        kond = (k['x'] * X + k['y'] * Y >= k['b'])
                    daerah_penyelesaian &= kond
                
                ax.imshow(daerah_penyelesaian.astype(int), extent=(0, max_x_grafik, 0, max_y_grafik), origin='lower', cmap='Greens', alpha=0.2)
                ax.scatter(x_opt, y_opt, color='red', marker='*', s=250, label=f'Optimal ({round(x_opt, 2)}, {round(y_opt, 2)})', zorder=5)
                
                ax.set_xlim((0, max_x_grafik - 2))
                ax.set_ylim((0, max_y_grafik - 2))
                ax.set_xlabel('Sumbu X', fontweight='bold')
                ax.set_ylabel('Sumbu Y', fontweight='bold')
                ax.legend(loc='upper right', fontsize='small')
                ax.grid(True, linestyle='--', alpha=0.5)
                fig.tight_layout()
                st.pyplot(fig)
            
            with tab_tabel:
                st.subheader("📋 Langkah-langkah Metode Simpleks Dinamis")
                st.markdown("💡 *Menggunakan **Metode Big-M** otomatis jika mendeteksi tanda $\ge$. Nilai penalti $M = 100.000$.*")
                if jenis_tujuan == "Minimalkan":
                    st.markdown("*(Nilai fungsi tujuan ditampilkan sebagai **-Z**. Abaikan tanda minus pada hasil akhir RHS).*")
                
                # --- LOGIKA GENERATOR TABLAEU SIMPLEKS DINAMIS ---
                M = 100000.0
                num_A = sum(1 for k in kendala_data if k['tanda'] == '>=')
                
                kolom = ['Z', 'x', 'y'] + [f's{i+1}' for i in range(int(num_kendala))] + [f'A{i+1}' for i in range(num_A)] + ['RHS']
                tableau = np.zeros((int(num_kendala) + 1, len(kolom)))
                var_basis = [''] * int(num_kendala) + ['Z']
                
                Cx, Cy = (c1, c2) if jenis_tujuan == "Maksimalkan" else (-c1, -c2)
                tableau[-1, 0] = 1.0
                tableau[-1, 1] = -Cx
                tableau[-1, 2] = -Cy
                
                current_A_idx = 3 + int(num_kendala)
                a_count = 0
                
                for i, k in enumerate(kendala_data):
                    tableau[i, 1] = k['x']
                    tableau[i, 2] = k['y']
                    tableau[i, -1] = k['b']
                    
                    s_col = 3 + i
                    if k['tanda'] == '<=':
                        tableau[i, s_col] = 1.0
                        var_basis[i] = f's{i+1}'
                    else:
                        tableau[i, s_col] = -1.0
                        tableau[i, current_A_idx] = 1.0
                        tableau[-1, current_A_idx] = M
                        var_basis[i] = f'A{a_count+1}'
                        current_A_idx += 1
                        a_count += 1
                
                for i in range(int(num_kendala)):
                    if var_basis[i].startswith('A'):
                        tableau[-1] -= M * tableau[i]
                
                iterasi = 0
                
                # Loop Iterasi OBE Simpleks
                while True:
                    z_row = tableau[-1, 1:-1]
                    
                    # Kondisi Optimal
                    if np.all(z_row >= -1e-5):
                        st.markdown(f"##### **Iterasi {iterasi} (Tabel Optimal)**")
                        df = pd.DataFrame(tableau, columns=kolom, index=var_basis)
                        df['Rasio'] = ['-'] * len(var_basis) # Tabel optimal tidak butuh rasio baru
                        st.dataframe(df.round(2), use_container_width=True)
                        st.info("✅ Tabel sudah optimal karena nilai baris Z tidak ada yang negatif.")
                        break
                        
                    # Menentukan Pivot
                    pivot_col = np.argmin(z_row) + 1
                    rhs = tableau[:-1, -1]
                    kol_pivot_val = tableau[:-1, pivot_col]
                    
                    rasio = np.full_like(rhs, np.inf)
                    rasio_display = []
                    for i in range(len(rhs)):
                        if kol_pivot_val[i] > 1e-5:
                            rasio[i] = rhs[i] / kol_pivot_val[i]
                            rasio_display.append(str(round(rasio[i], 2)))
                        else:
                            rasio_display.append("-")
                    rasio_display.append("-") # Untuk baris Z
                    
                    if np.all(rasio == np.inf):
                        st.markdown(f"##### **Iterasi {iterasi}**")
                        df = pd.DataFrame(tableau, columns=kolom, index=var_basis)
                        df['Rasio'] = rasio_display
                        st.dataframe(df.round(2), use_container_width=True)
                        st.error("🚨 Solusi tidak terbatas atau di luar batas daerah penyelesaian!")
                        break
                        
                    pivot_row = np.argmin(rasio)
                    var_keluar = var_basis[pivot_row]
                    var_masuk = kolom[pivot_col]
                    pivot_element = tableau[pivot_row, pivot_col]
                    
                    # Cetak Tabel Iterasi Saat Ini (Dilengkapi Kolom Rasio)
                    st.markdown(f"##### **Iterasi {iterasi}**")
                    df = pd.DataFrame(tableau, columns=kolom, index=var_basis)
                    df['Rasio'] = rasio_display
                    st.dataframe(df.round(2), use_container_width=True)
                    
                    # Cetak Keterangan Analisis Kunci Jawaban Pivot
                    with st.expander(f"🔍 Lihat Detail Analisis Kunci Jawaban Iterasi {iterasi}", expanded=True):
                        st.markdown(f"""
                        * 🔲 **Kolom Pivot:** Kolom `{var_masuk}` *(Nilai di baris Z paling negatif yaitu {round(tableau[-1, pivot_col], 2)})*
                        * 🔲 **Baris Pivot:** Baris `{var_keluar}` *(Hasil bagi RHS dengan kolom pivot yang positif terkecil yaitu {rasio_display[pivot_row]})*
                        * 🔲 **Elemen Pivot:** **`{round(pivot_element, 2)}`** *(Persilangan antara baris `{var_keluar}` dan kolom `{var_masuk}`)*
                        * 🔄 **Perubahan Basis:** Variabel **`{var_masuk}`** akan masuk ke kolom basis untuk menggantikan **`{var_keluar}`** pada iterasi berikutnya.
                        """)
                    st.markdown("---")
                    
                    # Operasi Baris Elementer (OBE)
                    tableau[pivot_row, :] = tableau[pivot_row, :] / pivot_element
                    for i in range(tableau.shape[0]):
                        if i != pivot_row:
                            faktor = tableau[i, pivot_col]
                            tableau[i, :] = tableau[i, :] - faktor * tableau[pivot_row, :]
                            
                    var_basis[pivot_row] = var_masuk
                    iterasi += 1
                    
                    if iterasi > 15:
                        st.warning("⚠️ Batas maksimal iterasi tercapai.")
                        break
        else:
            st.error("⚠️ Solusi tidak ditemukan! Pastikan angka batasan beririsan satu sama lain.")
    else:
        st.info("👈 Silakan pilih jumlah kendala, isi angkanya, lalu klik tombol **HITUNG SOLUSI**.")