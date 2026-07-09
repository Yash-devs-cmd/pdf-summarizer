from pydantic import BaseModel
import yaml

class DocumentConfig(BaseModel):
    filepath: str


class ChunkingConfig(BaseModel):
    chunk_size: int
    chunk_overlap: int


class EmbeddingConfig(BaseModel):
    model_name: str


class VectorStoreConfig(BaseModel):
    persist_directory: str


class RetrieverConfig(BaseModel):
    search_type: str
    k: int


class LLMConfig(BaseModel):
    model_name: str
    temperature: float


class Config(BaseModel):
    document: DocumentConfig
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    retriever: RetrieverConfig
    llm: LLMConfig
    
    
    
# utility to load yaml.
def load_config(path:str = 'config.yaml')-> Config:
    with open (path,'r') as file:
        data  = yaml.safe_load(file)
    return Config(**data) # dictionary unpacking.