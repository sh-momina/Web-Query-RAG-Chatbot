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
# from get_web_data import page_text

load_dotenv()

url = "https://www.comsats.edu.pk/"

loader = WebBaseLoader(url)

docs = loader.load()

# page_text = page_text

context_data = "\n\n".join(doc.page_content for doc in docs)

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 250
)

docs = splitter.create_documents(context_data)

# print(docs)

vector_store = FAISS.from_documents(
    documents=docs,
    embedding=OpenAIEmbeddings()
)

# print(vector_store.index_to_docstore_id)
# print(vector_store.get_by_ids(["cb844de8-2119-453a-b10b-f6dd76d172e1"]))
# print(vector_store.index_to_docstore_id)
# print = (vector_store.get_by_ids(["60852589-2245-4078-9050-ef25e1215470"]))

base_retriever = vector_store.as_retriever(search_kwargs = {"k" : 5})

llm = ChatOpenAI(model = "gpt-3.5-turbo")

compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_retriever=base_retriever,
    base_compressor=compressor
)

model = ChatOpenAI(model_name="gpt-4", temperature=0.2)

retrieved_data = compression_retriever.invoke("")

# print(retrieved_data)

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

def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text

parallel_chain = RunnableParallel({
    'context': compression_retriever ,
    'question': RunnablePassthrough()
})

result = parallel_chain.invoke("")
# print(result)

result = parallel_chain.invoke("when pakistan was formed")

# print(result)

final_chain = parallel_chain | prompt | model | parser

question = "is the topic of deep learning were discussed , if yes then what was discussed?"

retrieved_data = compression_retriever.invoke(question)

context_data = "\n\n".join(doc.page_content for doc in retrieved_data)

final_prompt = prompt.invoke(
    {
    "context" :context_data,
    "question" : question
    }
)

parser = StrOutputParser()

result = model.invoke(final_prompt)

print(final_prompt)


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




