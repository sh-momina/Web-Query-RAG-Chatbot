# 🌐 Web Query RAG Chatbot

A **Retrieval-Augmented Generation (RAG)** based chatbot built using **LangChain** and **OpenAI**, capable of answering questions about any webpage you provide.  
Just paste a webpage link — it will fetch the content, process it using loaders and splitters, and let you **chat intelligently with that page’s data**.

---

## 🚀 Features
- 🧠 RAG system using **LangChain** and **OpenAI**
- 🌍 Add any web page URL and query it
- 📑 Automatic content loading and text chunking
- 💬 Conversational interface powered by OpenAI models
- ⚙️ Modular and easy to extend

---

## 🧩 How It Works
1. **Load Web Data** – Extracts readable text from the provided web page using LangChain loaders.  
2. **Split Text** – Divides large text into smaller chunks using text splitters for efficient embedding.  
3. **Embed Chunks** – Generates embeddings using OpenAI’s embedding model.  
4. **Vector Store** – Saves embeddings for similarity-based search.  
5. **Ask Questions** – Retrieves the most relevant chunks and uses OpenAI to generate an accurate, context-aware answer.

---

## 🛠️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/sh-momina/Web-Query-RAG-Chatbot.git
cd Web-Query-RAG-Chatbot
