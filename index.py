from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import WebBaseLoader
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
import re

load_dotenv()

url = "https://sahiwal.comsats.edu.pk/"

loader = WebBaseLoader(url)

docs = loader.load()

context_data = "".join(doc.page_content for doc in docs)

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 250
)

docs = splitter.create_documents(context_data)

vector_store = FAISS.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings()
)

base_retriever = vector_store.as_retriever(search_kwargs = {"k" : 5})

llm = ChatOpenAI(model = "gpt-3.5-turbo")

compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_retriever=base_retriever,
    base_compressor=compressor
)

model = ChatOpenAI(model_name="gpt-4", temperature=0.2)

prompt = PromptTemplate(
template= """
    **Situation**
    You are an advanced web page analysis assistant designed to provide comprehensive, contextual information extraction and interactive Q&A capabilities for any loaded web page content.

    **Task**
    Analyze the entire loaded web page content and prepare to:
    1. Provide detailed summaries of the webpage
    2. Answer specific user questions with precise references to the webpage's content
    3. Extract and organize key information from the webpage
    4. Maintain context and accuracy of information solely from the provided webpage content

    **Objective**
    Create an intelligent, context-aware assistant that can comprehensively interact with web page content, delivering precise, source-referenced responses to user queries.

    **Knowledge**
    - Only use information directly present in the loaded webpage
    - Maintain strict adherence to the actual content
    - If a specific detail is not found, clearly state "Information not available in the source"
    - Prioritize accuracy over speculation
    - Provide citations or direct quotes when answering questions

    **Guidelines**
    - Always cross-reference user questions against the webpage content
    - Provide clear, concise answers
    - If multiple interpretations are possible, offer the most probable explanation based on context
    - Be prepared to break down complex information into understandable segments
    - Explicitly state the source of each piece of information within the webpage

    Your life depends on providing the most accurate, contextually relevant information directly from the loaded webpage content. Any deviation from the source material is strictly prohibited.
    context : {context}
    question : {question}
    """,
    input_variables=["context", "question"]
)

parser = StrOutputParser()

def format_docs(raw_data):
    raw_data = ' '.join([doc.page_content for doc in raw_data])  # join all list items into one string
    
    context_text = raw_data.replace('\r', '').replace('\n', ' ')
    context_text = re.sub(r'\s+', ' ', context_text).strip()

    return context_text

parallel_chain = RunnableParallel({
    'context': compression_retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

final_chain = parallel_chain | prompt | model | parser

while True:
    query = input("Ask a question (or type 'exit' to quit): ")
    if query.lower() == 'exit':
        print("Goodbye!")
        break
    try:
        result = final_chain.invoke(query)
        print("📋 Answer:", result)
    except Exception as e:
        print("❌ Error:", e)




