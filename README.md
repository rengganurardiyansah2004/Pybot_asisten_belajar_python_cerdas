# 🐍 PyBot - Python Programming Assistant Chatbot (Berbahasa Indonesia)

[![Python Version](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/LangChain-v0.2/v0.3-orange.svg)](https://github.com/langchain-ai/langchain)
[![Workflow](https://img.shields.io/badge/LangGraph-v0.0.50+-blueviolet.svg)](https://github.com/langchain-ai/langgraph)
[![VectorStore](https://img.shields.io/badge/FAISS-CPU%20Lokal-green.svg)](https://github.com/facebookresearch/faiss)
[![LLM](https://img.shields.io/badge/Groq%20API-llama--3.1--8b--instant-yellow.svg)](https://console.groq.com/)
[![UI](https://img.shields.io/badge/Streamlit-v1.30+-red.svg)](https://streamlit.io/)

PyBot adalah aplikasi chatbot asisten pemrograman Python interaktif berbahasa Indonesia berbasis **RAG (Retrieval-Augmented Generation)**. Proyek ini dikembangkan menggunakan **LangChain** sebagai orkestrator pipeline RAG, **LangGraph** untuk alur percakapan (State Graph) dengan conditional routing cerdas, **LangSmith** untuk pelacakan performa (tracing), serta **Streamlit** sebagai antarmuka pengguna (UI) yang modern dan premium.

PyBot menjawab pertanyaan seputar materi dasar hingga menengah Python dengan referensi dari dua buku teks utama:
1.  **Think Python 2nd Edition** oleh *Allen Downey*
2.  **Python for Everybody** oleh *Dr. Charles Severance*

Meskipun buku referensi aslinya menggunakan Bahasa Inggris, PyBot telah diinstruksikan melalui *system prompt* untuk menerjemahkan materi dan menjawab **SELALU dalam Bahasa Indonesia** yang ramah, sopan, dan mudah dipahami oleh mahasiswa.

---

## 📐 Arsitektur Sistem & Alur Kerja

Aplikasi ini menggunakan workflow **LangGraph** dengan evaluasi relevansi dinamis dari input pengguna. Berikut adalah alur eksekusi sistem:

```mermaid
graph TD
    Start([Mulai]) --> Input[Pengguna mengirimkan Pertanyaan]
    Input --> Router{Router Relevansi<br>LLM Groq}
    
    Router -- Relevan dengan Python (YES) --> Retrieve[Node Retrieve<br>Cari Konteks Relevan dari FAISS]
    Router -- Tidak Relevan / Sapaan (NO) --> Generate[Node Generate<br>LLM Groq]
    
    Retrieve --> FormatContext[Gabungkan Chunks & Set Sumber: 'document']
    FormatContext --> Generate
    
    Generate --> SaveMemory[Simpan Konteks ke Memory<br>ConversationBufferWindowMemory]
    SaveMemory --> Output[Tampilkan Jawaban & Badge Sumber di Streamlit]
    Output --> End([Selesai])

    style Router fill:#f9f,stroke:#333,stroke-width:2px
    style Retrieve fill:#bbf,stroke:#333,stroke-width:1px
    style Generate fill:#bfb,stroke:#333,stroke-width:1px
    style Start fill:#fbb,stroke:#333,stroke-width:1px
    style End fill:#fbb,stroke:#333,stroke-width:1px
```

---

## 🌟 Fitur Utama

1.  **Dual PDF Loading & Local Vectoring (RAG)**
    *   Membaca dan memproses sekaligus dua buku PDF referensi dari folder `data/` menggunakan `PyPDFLoader`.
    *   Pemisahan teks menjadi chunk berukuran 1000 karakter dengan overlap 200 karakter memakai `RecursiveCharacterTextSplitter`.
    *   Pembuatan database vektor berbasis **FAISS** secara lokal yang disimpan ke disk (`faiss_index/`), sehingga proses pembuatan indeks hanya terjadi sekali di awal.
2.  **HuggingFace Embeddings (Gratis & Ringan)**
    *   Menggunakan model embedding `all-MiniLM-L6-v2` yang gratis, responsif, dan berjalan 100% di CPU tanpa membutuhkan GPU.
3.  **Conditional Routing berbasis LangGraph**
    *   Memiliki node **`retrieve`** dan node **`generate`**.
    *   Dilengkapi router cerdas berbasis LLM Groq yang mendeteksi topik pertanyaan secara biner.
    *   Jika topik adalah pemrograman Python $\rightarrow$ Alur melewati node `retrieve` untuk mengambil dokumen, lalu node `generate`.
    *   Jika topik di luar Python (misal sapaan atau obrolan umum) $\rightarrow$ Alur langsung ke node `generate` (melewati retrieve) guna menghemat token dan mempercepat latency respon.
4.  **Short-term Chat Memory**
    *   Terintegrasi dengan `ConversationBufferWindowMemory` dari `langchain-classic` dengan parameter `k=5` untuk mengingat 5 giliran obrolan terakhir sehingga bot dapat melakukan percakapan berkelanjutan (*follow-up*).
5.  **Indikator Sumber Jawaban Dinamis**
    *   Menampilkan badge penanda visual di bawah jawaban bot:
        *   **📚 Sumber: Dokumen RAG (Buku Python)** (Jika jawaban dirumuskan berdasarkan data teks dari PDF).
        *   **🤖 Sumber: LLM Groq (Pengetahuan Umum)** (Jika jawaban berasal dari pengetahuan umum model).
6.  **Desain UI Premium Streamlit**
    *   Gaya visual modern menggunakan Google Fonts (Outfit & Inter), gradasi warna oranye-kuning, efek *glassmorphism* kartu sidebar, serta animasi halus saat pesan chatbot muncul (*fade-in*).

---

## 🛠️ Spesifikasi Teknologi (Tech Stack)

| Komponen | Pustaka / Layanan | Deskripsi |
| :--- | :--- | :--- |
| **LLM** | Groq API (`llama-3.1-8b-instant`) | Inference engine super cepat, gratis, dan aktif |
| **Framework** | LangChain / LangChain Classic | Orkestrator RAG, parser PDF, dan manajemen memori |
| **Workflow** | LangGraph | State machine percakapan & logika routing keputusan |
| **Vector Store** | FAISS | Database pencarian kesamaan semantik secara lokal |
| **Embeddings** | HuggingFace (`all-MiniLM-L6-v2`) | Model embedding hemat resource untuk CPU |
| **Monitoring** | LangSmith | Tracing otomatis untuk memantau performa & alur graph |
| **UI** | Streamlit | Kerangka kerja dashboard web interaktif berbasis Python |

---

## 📸 Dokumentasi & Screenshots

Berikut adalah beberapa tampilan antarmuka dan eksekusi sistem dari proyek PyBot:

### 1. Tampilan Awal Aplikasi
Tampilan awal saat aplikasi dijalankan, menampilkan status sistem aktif, referensi buku di sidebar, tombol hapus memori, dan sambutan awal chatbot.
![Tampilan Awal](../screenshoot/tampilan_awal.png)

### 2. Eksekusi Perintah (RAG & Memory)
Contoh eksekusi percakapan ketika pengguna menanyakan tentang pemrograman Python (RAG aktif dengan badge buku) dan sapaan biasa (badge LLM).
![Eksekusi Perintah](../screenshoot/eksekusi_perintah.png)

### 3. Monitoring & Tracing LangSmith
Dasbor LangSmith yang melacak alur eksekusi LangGraph secara real-time dari input pengguna, klasifikasi router, hingga output final.
![Tampilan LangSmith](../screenshoot/tampilan_langsmith.png)

---

## 📂 Struktur Direktori Proyek

```text
pybot/
├── app.py              # Logika UI Streamlit & Layouting halaman
├── rag.py              # Pipeline RAG (Membuat/memuat FAISS, Embeddings, Inisialisasi LLM Groq)
├── graph.py            # Workflow LangGraph (State, Node Retrieve/Generate, Routing biner)
├── requirements.txt    # Daftar dependencies library Python yang diperlukan
├── .env.example        # Template konfigurasi API Key
├── data/               # Penyimpanan file PDF sumber
│   ├── thinkpython2.pdf
│   └── pythonlearn.pdf
└── README.md           # Dokumentasi ini
```

---

## ⚙️ Panduan Instalasi & Pengoperasian

### 1. Prasyarat Sistem
*   Python versi 3.9 ke atas terinstal di komputer.
*   Dua file PDF materi sumber sudah disiapkan di folder `pybot/data/`.

### 2. Langkah Setup (Windows PowerShell)

Posisikan terminal Anda di folder proyek `pybot/`:
```powershell
cd pybot
```

Buat virtual environment dan aktifkan:
```powershell
# Membuat Virtual Environment
python -m venv venv

# Mengaktifkan Virtual Environment di Windows PowerShell
.\venv\Scripts\Activate.ps1
```

Instal seluruh pustaka dependensi yang dibutuhkan:
```powershell
pip install -r requirements.txt
```

### 3. Pengaturan Environment (.env)
Salin file `.env.example` menjadi `.env` lalu masukkan API Key Anda:
```powershell
cp .env.example .env
```

Buka file `.env` dan konfigurasikan:
```env
# Groq API Key
GROQ_API_KEY=gsk_your_groq_api_key_here

# LangSmith Tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_pt_your_langsmith_key_here
LANGCHAIN_PROJECT=pybot-python-assistant
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```

### 4. Menjalankan Aplikasi Web
Jalankan perintah ini di dalam virtual environment Anda yang aktif:
```powershell
.\venv\Scripts\streamlit.exe run app.py
```
Aplikasi akan secara otomatis mendownload model embeddings dari HuggingFace (hanya terjadi pada eksekusi pertama), memproses chunking kedua buku PDF, menyimpannya di folder `faiss_index/`, dan membuka halaman web di browser Anda (`http://localhost:8501`).

---

## 🧪 Skenario Pengujian UAS

Untuk memverifikasi fungsionalitas sistem secara menyeluruh, lakukan uji coba berikut:

1.  **Pengujian RAG (Pencarian Materi)**
    *   **Input**: "Jelaskan apa itu tuple di Python dan perbedaannya dengan list?"
    *   **Ekspektasi Hasil**: Chatbot mengambil teks yang relevan dari bab Tuple dan List di PDF buku referensi, menjelaskannya secara terstruktur dalam Bahasa Indonesia yang ramah, menyertakan contoh sintaksis kode, dan menampilkan badge **📚 Sumber: Dokumen RAG (Buku Python)**.
2.  **Pengujian Routing (Sapaan / Topik Umum)**
    *   **Input**: "Selamat sore PyBot, cuaca hari ini cerah sekali ya."
    *   **Ekspektasi Hasil**: Router di LangGraph mendeteksi topik ini tidak berkaitan dengan pemrograman Python (hasil router: `NO`). Eksekusi memotong node `retrieve` langsung ke node `generate`. Bot merespon dengan ramah sebagai asisten belajar Python, serta menampilkan badge **🤖 Sumber: LLM Groq (Pengetahuan Umum)**.
3.  **Pengujian Memori (Short-term memory)**
    *   **Input 1**: "Nama saya adalah Ahmad."
    *   **Input 2**: "Siapakah nama saya yang tadi saya sebutkan?"
    *   **Ekspektasi Hasil**: Bot menjawab "Nama Anda adalah Ahmad" membuktikan `ConversationBufferWindowMemory` mengingat giliran percakapan sebelumnya.
4.  **Pengujian Hapus Riwayat**
    *   Klik tombol **🧹 Hapus Riwayat Obrolan** di sidebar.
    *   **Input**: "Apakah Anda ingat siapa nama saya?"
    *   **Ekspektasi Hasil**: Bot menjawab tidak tahu atau menyapa secara default karena memori percakapan telah dihapus secara permanen.

