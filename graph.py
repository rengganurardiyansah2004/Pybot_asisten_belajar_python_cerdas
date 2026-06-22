from typing import TypedDict, List
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

# Definisikan struktur State untuk graph kita
class GraphState(TypedDict):
    question: str       # Pertanyaan dari pengguna
    chat_history: str   # Riwayat percakapan yang diformat dari memory
    context: List[str]  # Chunks konteks dokumen yang diambil oleh retriever
    answer: str        # Jawaban final dari LLM
    source: str        # Indikator sumber jawaban ("document" atau "llm")

def build_workflow(vectorstore, llm):
    """
    Membangun workflow LangGraph dengan 2 node: retrieve dan generate.
    Terdapat routing logika yang menguji apakah pertanyaan relevan dengan pemrograman Python.
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    def route_question(state: GraphState) -> str:
        """
        Conditional edge: Mengevaluasi apakah pertanyaan relevan dengan pemrograman Python.
        Mengembalikan 'relevant' untuk lanjut ke retrieve, atau 'not_relevant' langsung ke generate.
        """
        question = state["question"]
        print(f"[Graph Router] Mengecek relevansi pertanyaan: '{question}'")
        
        # System prompt khusus untuk menentukan kategori pertanyaan secara biner
        messages = [
            SystemMessage(content=(
                "Anda adalah sistem klasifikasi biner cerdas untuk chatbot pemrograman Python bernama PyBot.\n"
                "Tugas Anda adalah menentukan apakah pertanyaan pengguna relevan dengan topik pembelajaran/pemrograman Python "
                "(misalnya konsep dasar Python, sintaksis, perulangan, kondisi, fungsi, library Python, debugging, dsb.) "
                "atau jika itu adalah sapaan umum seperti 'halo', 'apa kabar', atau pertanyaan umum lainnya.\n\n"
                "Jawab HANYA dengan kata 'YES' jika pertanyaan tersebut relevan dengan pemrograman Python atau pembelajaran Python, "
                "atau 'NO' jika pertanyaan tersebut merupakan sapaan umum atau topik lain di luar pemrograman Python.\n"
                "DILARANG memberikan penjelasan tambahan atau menulis apa pun selain 'YES' atau 'NO'."
            )),
            HumanMessage(content=f"Pertanyaan: {question}")
        ]
        
        try:
            response = llm.invoke(messages)
            decision = response.content.strip().upper()
            print(f"[Graph Router] Hasil klasifikasi router: {decision}")
            if "YES" in decision:
                return "relevant"
            return "not_relevant"
        except Exception as e:
            print(f"[Graph Router Error] Terjadi kesalahan: {e}. Default ke 'relevant'.")
            # Jika Groq API mengalami limitasi atau error, fallback ke RAG
            return "relevant"

    def retrieve(state: GraphState):
        """
        Node Retrieve: Mengambil dokumen relevan dari FAISS vector store.
        """
        question = state["question"]
        print(f"[Graph Node] Mengambil konteks dokumen untuk pertanyaan: '{question}'")
        
        docs = retriever.invoke(question)
        context_texts = [doc.page_content for doc in docs]
        
        print(f"[Graph Node] Berhasil mengambil {len(context_texts)} chunks dokumen.")
        
        # Update state dengan konteks yang ditemukan dan ubah source menjadi "document"
        return {
            "context": context_texts,
            "source": "document"
        }

    def generate(state: GraphState):
        """
        Node Generate: Menghasilkan respon menggunakan LLM Groq berdasarkan state saat ini.
        """
        question = state["question"]
        context = state.get("context", [])
        chat_history = state.get("chat_history", "")
        source = state.get("source", "llm") # Jika dilewati langsung dari route, default ke "llm"
        
        print(f"[Graph Node] Menghasilkan jawaban. Sumber: {source}")
        
        # Setup system prompt berdasarkan apakah kita menggunakan konteks dokumen RAG
        if source == "document" and context:
            context_str = "\n\n".join(context)
            system_message = (
                "Kamu adalah asisten belajar Python bernama PyBot.\n"
                "Jawab SELALU dalam Bahasa Indonesia yang ramah, sopan, komunikatif, dan mudah dipahami oleh mahasiswa.\n"
                "Gunakan konteks dokumen Think Python dan Python for Everybody di bawah ini untuk menjawab pertanyaan pengguna.\n"
                "Berikan jawaban lengkap, jelaskan konsepnya dengan baik, sertakan contoh kode Python jika relevan.\n"
                "Jika informasi tentang pertanyaan tidak ada di dalam dokumen, katakan sejujurnya secara sopan bahwa informasi tersebut "
                "tidak ditemukan di buku panduan, kemudian jawablah berdasarkan pengetahuan umum pemrograman Python yang kamu miliki.\n\n"
                f"Konteks Dokumen:\n{context_str}"
            )
        else:
            # Skenario pertanyaan tidak relevan (general LLM) atau sapaan
            system_message = (
                "Kamu adalah asisten belajar Python bernama PyBot.\n"
                "Jawab SELALU dalam Bahasa Indonesia yang ramah, sopan, komunikatif, dan mudah dipahami oleh mahasiswa.\n"
                "Jelaskan secara ramah bahwa kamu adalah PyBot, asisten belajar pemrograman Python.\n"
                "Jika pengguna menyapa, sapalah kembali dengan hangat.\n"
                "Jika pengguna bertanya di luar topik pemrograman Python, jelaskan secara sopan bahwa tugas utamamu adalah membantu "
                "belajar Python, tetapi tetap berikan jawaban singkat atau solusi ramah jika memungkinkan."
            )
        
        # Sisipkan riwayat percakapan jika ada agar chatbot memiliki ingatan jangka pendek
        if chat_history:
            system_message += f"\n\nRiwayat Percakapan Sebelumnya (Gunakan ini untuk memahami konteks kelanjutan):\n{chat_history}"
            
        messages = [
            SystemMessage(content=system_message),
            HumanMessage(content=f"Pertanyaan: {question}")
        ]
        
        try:
            response = llm.invoke(messages)
            answer = response.content
        except Exception as e:
            answer = f"Maaf, terjadi kesalahan saat menghubungi server LLM Groq: {str(e)}"
            
        return {
            "answer": answer,
            "source": source
        }

    # Inisialisasi StateGraph
    workflow = StateGraph(GraphState)
    
    # Tambahkan Node
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    
    # Hubungkan START ke node menggunakan logika conditional routing
    workflow.add_conditional_edges(
        START,
        route_question,
        {
            "relevant": "retrieve",
            "not_relevant": "generate"
        }
    )
    
    # Hubungkan node retrieve ke node generate
    workflow.add_edge("retrieve", "generate")
    
    # Hubungkan node generate ke END
    workflow.add_edge("generate", END)
    
    # Compile workflow menjadi aplikasi siap pakai
    app = workflow.compile()
    return app
