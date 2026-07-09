import asyncio
import os
import uuid
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_mistralai import ChatMistralAI
from langchain_core.documents import Document
from config_entity.config import load_config
from pathlib import Path
load_dotenv()


def get_loader(filepath:str):
    ext = Path(filepath).suffix.lower()
    if ext == '.pdf':
        return PyPDFLoader(filepath)
    elif ext == '.docx':
        return Docx2txtLoader(filepath)
    else:
        raise ValueError(f'Unsupported file type: {ext}')


async def load_document(filepaths:list[str]):
    try:
        if not filepaths:
            raise ValueError('File does not exist')

        docs = []
        for filepath in filepaths:
            loader = get_loader(filepath)
            file_docs = await asyncio.to_thread(loader.load)
            if file_docs:
                docs.extend(file_docs)

        if not docs :
            raise FileNotFoundError('file has not been Found')
        # print(f'Documents are loaded : {docs}')

        print(f'{len(docs)} pages loaded from {len(filepaths)} document(s)')

        return docs

    except Exception as e:
        print(f'Error : {e}')
        return None

## For Cleaning the Text which is not Unicode(utf-8)
def clean_text(text: str) -> str:
    # remove characters that aren't valid utf-8 (causes tokenizer errors)
    text = text.encode('utf-8', errors='ignore').decode('utf-8')

    return text.strip()


def chunk_document(docs:list[Document],chunk_size:int,chunk_overlap:int):
    try:
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap)
        chunks = splitter.split_documents(docs)
        # return cleaned chunks.
        if not docs:
            raise
        cleaned_chunks =  []
        for chunk in chunks:
            chunk.page_content = clean_text(chunk.page_content)
            cleaned_chunks.append(chunk)
        print('Chunks have been Cleaned')
        return cleaned_chunks


    except Exception as e:
        print(f'Error : {e}')
        return None

async def embed_document(chunks:list[Document],model_name :str,persist_directory:str):
    try:
        embed_model = HuggingFaceEmbeddings(model_name=model_name)


        vector_store = await asyncio.to_thread(Chroma.from_documents,chunks,embed_model,persist_directory=persist_directory)

        if not vector_store:
            raise

        print(f'Embeddings have been Generated {vector_store}')

        return vector_store

    except Exception as e:
        print(f'Error :  {e}')


def retrieve_document_Object(search_type:str,k:int,vector_store:Chroma):

    retriever =vector_store.as_retriever(
        search_type=search_type,
        search_kwargs = {"k":k}
    )
    # print('Retrived Chunks')

    return retriever

def prompt_template():
    template = """Answer the question using only the context below.
    If the answer is not in the context, say you don't know.

    Context:
    {context}

    Question:
    {question}

    Answer:"""

    return ChatPromptTemplate.from_template(template)


async def llm_response(model_name:str,temperature:float , context:str|None , query:str):
    try:
        llm = ChatMistralAI(model_name=model_name,temperature=temperature)

        prompt = prompt_template()

        formatted_prompt = prompt.format(context=context, question=query)

        result = await llm.ainvoke(formatted_prompt)

        if not result:
            print('Result is Not Found')

        return result.content
    except Exception as e:
        print(f'Error is {e}')


async def retreive_document(retriever,query:str)->str|None:
    try:
        retrieved_docs = await asyncio.to_thread(retriever.invoke , query)
        contents = []

        for doc in retrieved_docs:
            contents.append(doc.page_content)

        return "\n\n".join(contents) # convert the list into strings
    except Exception as e:
        print(f'Error is :{e}')
        return None


# function to ingest / load documents and chunk them
async def ingestion(config, filepaths:list[str]|None = None):
    docs = await load_document(filepaths or [config.document.filepath])

    if not docs:
        return

    chunks = chunk_document(docs , chunk_size=config.chunking.chunk_size , chunk_overlap=config.chunking.chunk_overlap)

    return chunks

# function to create embeddings and retrieve them from chroma-db
async def retrival(config,chunks):

    # unique persist directory per call so embeddings from different
    # documents/sessions never mix in the same chroma collection
    persist_directory = os.path.join(config.vector_store.persist_directory, str(uuid.uuid4()))

    vector_store = await embed_document(chunks ,config.embedding.model_name , persist_directory)

    if not vector_store:
        return

    retriver = retrieve_document_Object(config.retriever.search_type, config.retriever.k, vector_store)

    if not retriver:
        return

    return retriver

# function to generate llm response based on query
async def generation(config,retriver,query):

    retreived_documents = await retreive_document(retriver,query)
    if not retreived_documents:
        return None

    answer = await llm_response(config.llm.model_name , config.llm.temperature , retreived_documents , query)

    return answer

async def main():
    # load pdf --> Done
    # split pdf into chunks --> Done
    # embed chunks --> Done
    # store embedding into chroma vector store db --> Done
    # retrive chunks --> Done
    # Invoke Retreiver -> Done
    # prompt Template  -> Done
    # Model Invoke and return Result -> Done


    config = load_config()

    chunks = await ingestion(config)

    if not chunks :
        return

    retriver = await retrival(config,chunks)

    if not retriver:
        return

    query = input('Enter your Query').strip().lower()

    answer = await generation(config,retriver,query)

    if not answer:
        return

    print(answer)

if __name__ =="__main__":
    asyncio.run(main())
