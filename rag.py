import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

# Load environment variables dari file .env
load_dotenv()

# Definisikan path absolut berdasarkan lokasi file ini
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FAISS_DIR = os.path.join(BASE_DIR, "faiss_index")

# Daftar file PDF yang harus diproses
PDF_FILES = ["thinkpython2.pdf", "pythonlearn.pdf"]

def check_pdf_files():
    """
    Memeriksa apakah kedua file PDF yang diperlukan tersedia di folder data/.
    Mengembalikan list of path jika lengkap, atau None jika ada yang kurang.
    """
    missing_files = []
    pdf_paths = []
    
    # Buat folder data jika belum ada
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    for file_name in PDF_FILES:
        file_path = os.path.join(DATA_DIR, file_name)
        if not os.path.exists(file_path):
            missing_files.append(file_name)
        else:
            pdf_paths.append(file_path)
            
    if missing_files:
        return False, missing_files
    return True, pdf_paths

def get_embeddings():
    """
    Inisialisasi HuggingFace Embeddings menggunakan model 'all-MiniLM-L6-v2'.
    Model ini sangat ringan, cepat, dan berjalan dengan baik di CPU.
    """
    print("[PyBot] Menginisialisasi HuggingFace Embedding model (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    return embeddings

def init_vectorstore():
    """
    Fungsi untuk membuat vector store baru dari dokumen PDF atau memuat yang sudah ada di lokal.
    Jika folder faiss_index sudah ada, program akan memuat indeks yang tersimpan di disk.
    Jika belum ada, program akan meload file PDF, melakukan chunking, dan menyimpannya ke disk.
    """
    embeddings = get_embeddings()
    
    # 1. Cek jika vector store lokal sudah ada
    if os.path.exists(FAISS_DIR) and os.path.exists(os.path.join(FAISS_DIR, "index.faiss")):
        print(f"[PyBot] Memuat FAISS Vector Store dari lokal: {FAISS_DIR} ...")
        # Mengizinkan deserialisasi berbahaya secara aman karena file FAISS dibuat oleh program lokal kita sendiri
        vectorstore = FAISS.load_local(FAISS_DIR, embeddings, allow_dangerous_deserialization=True)
        return vectorstore
        
    # 2. Jika tidak ada, periksa keberadaan PDF
    success, result = check_pdf_files()
    if not success:
        missing_str = ", ".join(result)
        raise FileNotFoundError(
            f"File PDF berikut tidak ditemukan di folder '{DATA_DIR}': {missing_str}. "
            f"Silakan letakkan kedua file tersebut di folder data/ terlebih dahulu."
        )
        
    pdf_paths = result
    all_docs = []
    
    # 3. Load PDF satu per satu
    for path in pdf_paths:
        file_name = os.path.basename(path)
        print(f"[PyBot] Loading file PDF: {file_name}...")
        try:
            loader = PyPDFLoader(path)
            docs = loader.load()
            print(f"[PyBot] Berhasil meload {len(docs)} halaman dari {file_name}")
            all_docs.extend(docs)
        except Exception as e:
            raise RuntimeError(f"Gagal membaca PDF {file_name}: {str(e)}")
            
    # 4. Split Dokumen menjadi Chunks (chunk_size=1000, overlap=200)
    print(f"[PyBot] Memisahkan {len(all_docs)} halaman menjadi chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(all_docs)
    print(f"[PyBot] Berhasil membuat {len(chunks)} chunks dari dokumen.")
    
    # 5. Buat FAISS Vector Store & Simpan ke Lokal
    print("[PyBot] Membuat FAISS Vector Store lokal dari chunks. Proses ini mungkin memakan waktu beberapa menit di CPU...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    # Simpan index FAISS ke disk
    vectorstore.save_local(FAISS_DIR)
    print(f"[PyBot] Vector store berhasil dibuat dan disimpan di '{FAISS_DIR}'!")
    
    return vectorstore

def get_llm():
    """
    Inisialisasi Groq LLM model llama3-8b-8192.
    """
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key or groq_api_key == "your_groq_api_key_here":
        raise ValueError("GROQ_API_KEY belum dikonfigurasi di file .env!")
        
    # Menggunakan model llama-3.1-8b-instant yang responsif, aktif, dan gratis
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=0.2, # Temperature rendah agar jawaban lebih akurat dan terfokus pada fakta
        groq_api_key=groq_api_key
    )
    return llm
