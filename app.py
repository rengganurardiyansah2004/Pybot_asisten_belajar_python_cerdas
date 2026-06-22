import streamlit as st
import os
import sys
from dotenv import load_dotenv

# Pastikan path modul lokal diimpor dengan benar
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from rag import check_pdf_files, init_vectorstore, get_llm
from graph import build_workflow
try:
    # pyrefly: ignore [missing-import]
    from langchain.memory import ConversationBufferWindowMemory
except ImportError:
    from langchain_classic.memory import ConversationBufferWindowMemory

# Load environment variables
load_dotenv()

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="PyBot - Python Programming Assistant",
    page_icon="🐍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk Desain Premium (Aesthetics & Animations)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Outfit:wght@400;600;700&display=swap');

/* Terapkan font modern */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Outfit', sans-serif;
    font-weight: 600;
}

/* Judul Utama Efek Gradient */
.main-title {
    background: linear-gradient(135deg, #FF8008 0%, #FFC837 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.8rem;
    font-weight: 700;
    margin-bottom: 0.1rem;
    text-align: center;
}

.sub-title {
    color: #888888;
    text-align: center;
    font-size: 1.1rem;
    margin-bottom: 1.8rem;
}

/* Badge Indikator Sumber Jawaban */
.badge-doc {
    background: linear-gradient(135deg, #11998e, #38ef7d);
    color: white !important;
    padding: 3px 10px;
    border-radius: 50px;
    font-size: 0.72rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    margin-top: 5px;
    box-shadow: 0 2px 5px rgba(56, 239, 125, 0.2);
}

.badge-llm {
    background: linear-gradient(135deg, #FF416C, #FF4B2B);
    color: white !important;
    padding: 3px 10px;
    border-radius: 50px;
    font-size: 0.72rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    margin-top: 5px;
    box-shadow: 0 2px 5px rgba(255, 75, 43, 0.2);
}

/* Box Dekoratif di Sidebar */
.sidebar-card {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.1);
    padding: 15px;
    border-radius: 12px;
    margin-bottom: 15px;
}

/* Animasi Fade In untuk Chat Message */
.stChatMessage {
    animation: fadeIn 0.4s ease-out;
}

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(8px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}
</style>
""", unsafe_allow_html=True)

# Inisialisasi Cache RAG & LangGraph agar aplikasi responsif
@st.cache_resource(show_spinner=False)
def load_rag_pipeline_and_graph():
    """
    Fungsi caching untuk memuat vector store FAISS dan menyusun LangGraph workflow.
    Mencegah inisialisasi berulang pada setiap interaksi Streamlit.
    """
    # 1. Cek keberadaan file PDF
    pdf_status, pdf_check_result = check_pdf_files()
    if not pdf_status:
        return None, None, {"status": "missing_pdfs", "files": pdf_check_result}
        
    try:
        # 2. Muat/Buat Vector Store FAISS
        vectorstore = init_vectorstore()
        # 3. Muat Groq LLM
        llm = get_llm()
        # 4. Susun LangGraph Workflow
        graph = build_workflow(vectorstore, llm)
        return vectorstore, graph, None
    except Exception as e:
        return None, None, {"status": "error", "message": str(e)}

# Memuat RAG dan LangGraph dengan spinner
with st.spinner("Menginisialisasi PyBot & Memproses Dokumen PDF (FAISS)..."):
    vectorstore, graph, error_info = load_rag_pipeline_and_graph()

# ==================== SIDEBAR ====================
st.sidebar.markdown("<h2 style='text-align: center;'>🐍 PyBot Setup</h2>", unsafe_allow_html=True)

# Status Dokumen & API Keys
st.sidebar.markdown("### 📊 Status Sistem")
if error_info:
    if error_info["status"] == "missing_pdfs":
        st.sidebar.error("❌ PDF Belum Siap")
    else:
        st.sidebar.error("❌ Error Setup")
else:
    st.sidebar.success("✅ PyBot Siap & Terhubung")

# Menampilkan informasi buku referensi
st.sidebar.markdown("""
<div class="sidebar-card">
    <h4 style='color: #FF8008; margin-top: 0;'>📚 Buku Referensi RAG</h4>
    <ul style='padding-left: 20px; font-size: 0.9rem;'>
        <li><b>Think Python 2nd Edition</b> (Allen Downey)</li>
        <li><b>Python for Everybody</b> (Dr. Charles Severance)</li>
    </ul>
    <p style='font-size: 0.8rem; color: #888;'>Sistem akan secara otomatis mencari konteks dari kedua buku ini untuk menjawab pertanyaan relevan Python.</p>
</div>
""", unsafe_allow_html=True)

# Tombol untuk mereset memori percakapan
st.sidebar.markdown("### ⚙️ Kontrol Percakapan")
if st.sidebar.button("🧹 Hapus Riwayat Obrolan", use_container_width=True):
    if "messages" in st.session_state:
        st.session_state.messages = []
    if "memory" in st.session_state:
        st.session_state.memory.clear()
    st.toast("Riwayat percakapan telah dibersihkan!", icon="🧹")
    st.rerun()

# Metadata Tambahan
st.sidebar.markdown("""
<div style='margin-top: 30px; font-size: 0.8rem; color: #888; text-align: center;'>
    UAS NLP - Python Programming Chatbot<br>
    © 2026 PyBot Project
</div>
""", unsafe_allow_html=True)


# ==================== MAIN UI PANEL ====================
st.markdown("<h1 class='main-title'>PyBot</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Python Programming Assistant Chatbot (RAG + LangGraph)</p>", unsafe_allow_html=True)

# Cek jika ada error penyiapan PDF atau API key
if error_info:
    if error_info["status"] == "missing_pdfs":
        st.error("### ⚠️ Langkah Penting Diperlukan: PDF Tidak Ditemukan")
        st.markdown(f"""
        Untuk menjalankan PyBot, Anda harus menyediakan dua buku PDF berikut di dalam folder **`data/`**:
        1. **`thinkpython2.pdf`**
        2. **`pythonlearn.pdf`**
        
        **Langkah-langkah penyiapan:**
        * Buat folder bernama `data` di dalam folder proyek `pybot/` (jika belum ada).
        * Simpan kedua file PDF tersebut dengan nama file yang tepat seperti tercantum di atas.
        * Lokasi folder saat ini: `{os.path.join(BASE_DIR, 'data')}`
        
        Setelah PDF diletakkan di sana, silakan klik tombol di bawah untuk menyegarkan dan memproses dokumen.
        """)
        if st.button("🔄 Refresh & Proses Ulang PDF", type="primary"):
            st.cache_resource.clear()
            st.rerun()
            
    else:
        st.error("### ❌ Terjadi Kesalahan saat Memuat Aplikasi")
        st.markdown(f"""
        Detail Kesalahan: `{error_info['message']}`
        
        **Kemungkinan Solusi:**
        * Pastikan Anda telah menyalin file `.env.example` menjadi `.env` dan mengisi `GROQ_API_KEY` Anda.
        * Periksa koneksi internet Anda untuk inisialisasi model HuggingFace embedding pertama kali.
        """)
        if st.button("🔄 Coba Lagi"):
            st.cache_resource.clear()
            st.rerun()
            
    st.stop()

# Jika sistem RAG siap, inisialisasi memori percakapan
if "messages" not in st.session_state:
    st.session_state.messages = []

# Inisialisasi ConversationBufferWindowMemory dengan k=5 (mengingat 5 turn terakhir)
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferWindowMemory(
        k=5, 
        return_messages=False # Dapatkan output string terformat
    )

# Render pesan percakapan yang ada di riwayat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "source" in msg:
            if msg["source"] == "document":
                st.markdown('<span class="badge-doc">📚 Sumber: Dokumen RAG (Buku Python)</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="badge-llm">🤖 Sumber: LLM Groq (Pengetahuan Umum)</span>', unsafe_allow_html=True)

# Input Chat dari Pengguna
if user_input := st.chat_input("Tanyakan tentang pemrograman Python (misal: 'Bagaimana membuat fungsi?', atau sapa PyBot)"):
    # 1. Tampilkan pesan pengguna di layar
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # 2. Ambil riwayat chat sebelumnya dari memori
    chat_history_str = st.session_state.memory.load_memory_variables({})["history"]
    
    # 3. Jalankan pipeline RAG melalui LangGraph
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        with st.spinner("PyBot sedang berpikir..."):
            inputs = {
                "question": user_input,
                "chat_history": chat_history_str,
                "context": [],
                "answer": "",
                "source": ""
            }
            
            try:
                # Panggil LangGraph workflow
                result = graph.invoke(inputs)
                
                answer = result["answer"]
                source = result["source"]
                
                # Tampilkan hasil jawaban
                message_placeholder.markdown(answer)
                
                # Tampilkan Badge Indikator Sumber Jawaban
                if source == "document":
                    st.markdown('<span class="badge-doc">📚 Sumber: Dokumen RAG (Buku Python)</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="badge-llm">🤖 Sumber: LLM Groq (Pengetahuan Umum)</span>', unsafe_allow_html=True)
                
                # 4. Simpan ke Memory Percakapan
                st.session_state.memory.save_context(
                    {"input": user_input},
                    {"output": answer}
                )
                
                # Simpan ke riwayat session state Streamlit
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "source": source
                })
                
            except Exception as e:
                error_msg = f"Terjadi kesalahan saat memproses pertanyaan Anda: {str(e)}"
                message_placeholder.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                    "source": "error"
                })
