import os
import shutil
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

# --- Imports ---
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
# NEW: Using Groq instead of Google
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# 1. Configuration
load_dotenv()
app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
DB_PATH = 'chroma_db'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Check Groq Key
if "GROQ_API_KEY" not in os.environ:
    raise ValueError("GROQ_API_KEY is missing from .env file")

# 2. Shared Utilities
def get_vectorstore():
    # Local Embeddings (CPU) - No Rate Limits
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    return vectorstore

# 3. API Endpoints

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "active", "message": "Academic Notes Intelligence API (Groq Edition) is running"})

@app.route('/upload', methods=['POST'])
def upload_notes():
    if 'files' not in request.files:
        return jsonify({"error": "No files part in the request"}), 400
    
    files = request.files.getlist('files')
    documents = []
    
    try:
        for file in files:
            if file.filename == '': continue
            file_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(file_path)
            
            if file.filename.endswith(".pdf"):
                loader = PyPDFLoader(file_path)
                documents.extend(loader.load())
            elif file.filename.endswith(".txt"):
                loader = TextLoader(file_path)
                documents.extend(loader.load())
        
        if not documents:
            return jsonify({"error": "No valid documents processed"}), 400

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(documents)

        print(f"Embedding {len(splits)} chunks locally...")
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        Chroma.from_documents(documents=splits, embedding=embeddings, persist_directory=DB_PATH)

        return jsonify({"message": "Notes processed successfully", "chunks_created": len(splits)}), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        for f in os.listdir(UPLOAD_FOLDER):
            try: os.remove(os.path.join(UPLOAD_FOLDER, f))
            except: pass

@app.route('/ask', methods=['POST'])
def ask_question():
    data = request.json
    question = data.get("question")
    if not question:
        return jsonify({"error": "Question is required"}), 400

    try:
        # 1. Retrieve Docs
        vectorstore = get_vectorstore()
        docs = vectorstore.similarity_search(question, k=5)
        
        # 2. Prepare Context
        context_text = "\n\n".join([doc.page_content for doc in docs])

        # 3. Setup Prompt
        system_prompt = (
            "You are an academic assistant. Answer strictly based on the context below."
            "\n\nContext: {context}"
            "\n\nRules:"
            "\n1. If the answer is not in the context, say EXACTLY: 'Information not available in the notes.'"
            "\n2. Do not hallucinate or use outside knowledge."
            "\n3. Keep answers concise and academic."
            "\n4. Cite the page number if available."
        )
        
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        
        # 4. Generate Answer (Using Groq / Llama-3)
        # Llama-3-8b is incredibly fast and smart
        llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1)
        
        final_prompt = prompt_template.format_messages(context=context_text, input=question)
        response = llm.invoke(final_prompt)

        # 5. Format Output
        sources = []
        for doc in docs:
            sources.append({
                "page": doc.metadata.get("page", "Unknown"),
                "source": os.path.basename(doc.metadata.get("source", "Unknown")),
                "snippet": doc.page_content[:150] + "..."
            })

        return jsonify({
            "answer": response.content,
            "sources": sources
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/reset', methods=['DELETE'])
def reset_db():
    try:
        if os.path.exists(DB_PATH):
            shutil.rmtree(DB_PATH)
        return jsonify({"message": "Knowledge base reset successfully."}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)