# Construimos un asistente que pueda responder preguntas sobre términos y condiciones
# de Bayer para proveedores

import os
from pathlib import Path # Para que la ruta se construya a partir de la ubicación del propio script
from pinecone import Pinecone, ServerlessSpec #Usar Pinecone base vectorial en la Cloud
from langchain_openai import OpenAIEmbeddings, ChatOpenAI #Embedding y LLM respectivamente
from langchain_pinecone import PineconeVectorStore #Conexión entre LangChain y Pinecone. Envia embeddings al indice de Pinecone
from langchain_community.document_loaders import PyPDFLoader #Lector de PDFs
from langchain_text_splitters import RecursiveCharacterTextSplitter #Fragmenta los datos
from langchain_core.prompts import ChatPromptTemplate #Arma el mensaje que le mandamos al modelo LLM
from langchain_core.runnables import RunnableParallel, RunnablePassthrough #Usados para pasar la pregunta y recibir las respuestas que se añaden al contexto
from dotenv import dotenv_values # Usa el archivo .env para cargar keys y variables de entorno

# Configurar el cliente de Pinecone y OpenAI

#Llama a las API_keys del archivo .env
config = dotenv_values(interpolate=False)
pinecone_api_key = config.get("PINECONE_API_KEY")
openai_api_key = config.get("OPENAI_API_KEY")
if pinecone_api_key and openai_api_key:
    print("✅ API keys cargadas desde el archivo .env. (No la compartas con nadie).")
  
else:
    print("❌ No se encontró una API key. Pegala en el archivo .env como ..._API_KEY=...")

# Nombre del índice y namespace en Pinecone
INDEX_NAME = "bayer-codigo-proveedores"
NAMESPACE = "bayer-proveedores" #Permite separar datos que tengamos en el mismo índice en otros proyectos.

# Ruta local del PDF de Bayer
carpeta_script = Path(__file__).resolve().parent # __file__ es la ruta de este archivo código de python
PDF_PATH = str(carpeta_script.parent / "documentos_bayer" / "terminosycondicionesbayerlatam.pdf")


# Parámetros de fragmentación del texto
CHUNK_SIZE = 800 # Tamaño de cada fragmento
CHUNK_OVERLAP = 150 # Cuantos caracteres se solapan entre fragmento

# CARGAR PDF, CREAR DOCUMENTOS Y FRAGMENTARLOS EN CHUNKS

# Cargamos el PDF como lista de documentos (una lista por página)
loader = PyPDFLoader(PDF_PATH)
docs_raw = loader.load()
print(f"\nNúmero de páginas cargadas: {len(docs_raw)}")

# Definimos el splitter para crear chunks manejables
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ".", " ", ""], # Corta respetando párrafos, puntos y comas cuando se puede en ese orden de preferencia 
)

# Mandamos cortar en chunks (fragmentos) con método split_documents
docs_chunks = text_splitter.split_documents(docs_raw)
print(f"\nNúmero de chunks generados: {len(docs_chunks)}")
print("\nEjemplo de chunk (primeros 500 caracteres):\n")
print(docs_chunks[0].page_content[:500])

# INICIALIZAR PINECONE Y CREAR UN ÍNDICE SERVERLESS PARA EL RAG

# Inicializamos el cliente de Pinecone con la API key (usando archivo .env)
pc = Pinecone(api_key = pinecone_api_key)

# Revisamos si el índice ya existe en el proyecto
existing_indexes = [idx["name"] for idx in pc.list_indexes()] # Genera una lista con los nombres de indices de la bbdd Pinecone

if INDEX_NAME not in existing_indexes:
    print(f" Creando índice '{INDEX_NAME}' en Pinecone...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536, # Dimensión de text-embedding-3-small OpenAI
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1" # plan gratuito
        )
    )
    print("\n Indice creado correctamente.")
else:
    print(f"\n El índice '{INDEX_NAME}' ya existe; no se vuelve a crear")

# Obtenemos el objeto Index de Pinecone usando el nombre del Index
pinecone_index = pc.Index(INDEX_NAME)
print(f"\n Conectado al índice '{INDEX_NAME}' en Pinecone")

# CREAR EMBEDDINGS CON OPENAI Y SUBIR LOS CHUNKS A PINECONE

# Definimos el modelo de embedding de OpenAI
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=openai_api_key
    ) # Modelo de pago

# Vectorizamos y almacenamos los chunks en la cloud de la bbdd Pinecone
# (from_documents no reenvía la api_key; pasamos el índice ya conectado con la key del .env)
docsearch = PineconeVectorStore(
    index=pinecone_index, # Índice serverless ya conectado con la key del .env
    embedding=embeddings,
    namespace=NAMESPACE, # para separar estos datos de otros posibles índices/namespaces
)
# IDs fijos: al re-ejecutar se sobrescriben los mismos vectores en vez de duplicarlos
ids = [f"bayer-{i}" for i in range(len(docs_chunks))]
docsearch.add_documents(docs_chunks, ids=ids) # Lo hacemos así para que tome la api_key y no la busque en el entorno local
print("\nChunks embebidos y enviados a Pinecone correctamente.")

# VERIFICAR EN PINECONE CUANTOS VECTORES SE ALMACENARON
# Pedimos las estadísticas del índice
stats = pinecone_index.describe_index_stats() #Devuelve un diccionario

# Extraemos datos principales
dimension     = stats.get("dimension", "N/A")
metric        = stats.get("metric", "N/A")
total_vectors_count = stats.get("total_vector_count", "N/A")
vector_type   = stats.get("vector_type", "N/A")
namespaces    = stats.get("namespaces", {})  # es un diccionario

print("\n=== Resumen del Índice en Pinecone ===")
print(f"Dimensión:           {dimension}")
print(f"Métrica:             {metric}")
print(f"Vector type:         {vector_type}")
print(f"Total de vectores:   {total_vectors_count}")
print(f"Namespaces:          {list(namespaces.keys())}")
print("\nDetalle por namespace:")
for ns, data in namespaces.items():
    print(f" - {ns}: {data.get('vector_count', 0)} vectores")

# Construir el retriever a partir del índice de Pinecone

#  Para acceder a un indice ya existente con sus vectores ya creados:
# docsearch = PineconeVectorStore.from_existing_index(
#     index_name=INDEX_NAME,
#     embedding=embeddings,
#     namespace=NAMESPACE,
# )

# Definimos cuantas top k vamos a recibir de Pinecone
retriever = docsearch.as_retriever(
    search_type="similarity", # Ordenar los resultado por similitud
    search_kwargs={"k": 4}, # número de chunks a recuperar por pregunta
)
print("Retriever creado a partir del índice Pinecone.")

# Definir el modelo de chat, prompt y la cadena RAG
# Modelo de chat (ajusta el modelo según tu cuenta)
llm = ChatOpenAI(
    model="gpt-4.1-mini", # modelo LLM que cuesta dinero
    temperature=0.1, # respuestas más objetivas, y no imaginativas
    api_key=openai_api_key
)
# Definimos el Prompt siguiendo la filosofia RAG para el documento de Bayer
template ="""
Eres un asistente especializado en el Código de Conducta para Proveedores de Bayer.
Respondes SIEMPRE en español latinoamericano, de forma clara y profesional.

Usa EXCLUSIVAMENTE la información del contexto para responder.
Si la pregunta no se puede responder con el contexto, di claramente
que la información no está en el documento.

Pregunta del usuario:
{question}

Contexto:
{context}
"""

prompt = ChatPromptTemplate.from_template(template)
print("Modelo de chat y prompt RAG configurados.")

#Construir la cadena RAG (Retrieve + Generate)

# Usando esta función solo permanecen los fragmentos de texto, separados por lineas en blanco.
# Descarta doc.metadata y doc.id para no cargar de contexto innecesario y ahorrar tokens al modelo
def formatear_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs) #Unimos los textos

# el retriever usa esa misma pregunta para buscar en Pinecone los fragmentos con mayor similitud semántica
rag_chain = (
    {
        "question": RunnablePassthrough(), # pasa la pregunta tal cual
        "context": retriever | formatear_docs, # Devuelve los fragmentos mas parecidos semanticamente a la pregunta. 
    }
    | prompt # armamos el mensaje final para el modelo de chat
    | llm # llamamos al modelo de OpenAI. Recibirá el contexto ( los Tops K) Y devolverá la respuesta en Lenguaje natural
)
print("Cadena RAG construida correctamente.")

#Probar la cadena RAG con una pregunta de ejemplo
pregunta = (
    "Según el Código de Conducta para Proveedores de Bayer, "
    "¿que expectativas tiene Bayer sobre el comportamiento ético de sus proveedores?"
)

respuesta = rag_chain.invoke(pregunta) # Se pasa la pregunta y el contexto. Y devuelve las top k que son enviadas al LLMs. Y LLM devuelve respuesta en lenguaje natural
print("\nPregunta:")
print(pregunta)
print("\nRespuesta generada por el modelo:")
print(respuesta.content)

# Ver fragmentos utilizados para responder
print("\n--- Fragmentos utilizados ---")

# Volver a obtener los fragmentos relevantes directamente desde el retriever
# Para ver que fragmentos Top k ha recibido el modelo LLM
fragmentos = retriever.invoke(pregunta)

# Mostrar cada fragmento
for i, doc in enumerate(fragmentos, start=1):
    print(f"\nFragmento {i} - Página {doc.metadata.get('page', 'N/A')}:")
    print(doc.page_content[:400]) # mostramos los primeros 400 caracteres
    print("--------")

# Limpieza OPCIONAL del índice
# OJO: si ejecutas esto, se borra TODO el índice en Pinecone.

# pc.delete_index(name=INDEX_NAME)
# print(f"Índice '{INDEX_NAME}' eliminado en Pinecone.")

# Los IDs dependen del orden de los chunks. Si cambias CHUNK_SIZE o CHUNK_OVERLAP, 
# saldrán menos chunks y en Pinecone quedarán los vectores viejos sobrantes. 
# En ese caso, borra antes el namespace con pinecone_index.delete(delete_all=True, namespace=NAMESPACE).