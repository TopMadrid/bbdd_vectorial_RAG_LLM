import os # Manejo de variables entorno, rutas del s.o.
from pathlib import Path # Para que la ruta se construya a partir de la ubicación del propio script
from langchain_community.document_loaders import PyPDFLoader #Carga PDFs
from langchain_text_splitters import RecursiveCharacterTextSplitter #División en fragmentos - chunking
from langchain_openai import OpenAIEmbeddings, ChatOpenAI #embeddings y chat
from langchain_chroma import Chroma #base vectorial
from langchain_core.prompts import ChatPromptTemplate # Prompting
from langchain_core.runnables import RunnableParallel, RunnablePassthrough #construcción cadena RAG
from dotenv import dotenv_values # Usa el archivo .env para cargar keys y variables de entorno

# Configurar el cliente de OpenAI
config = dotenv_values(interpolate=False)
api_key = config.get("OPENAI_API_KEY")
if api_key:
    print("✅ API key cargada desde el archivo .env. (No la compartas con nadie).")
  
else:
    print("❌ No se encontró la API key. Pegala en el archivo .env como OPENAI_API_KEY=...")

# Cargar un PDF real desde disco con el loader como una lista para LangChain
# La ruta se construye desde la carpeta de este script (no desde la carpeta donde se ejecuta),
# así funciona igual si lo lanzas desde la raíz del repo o desde langchain_practicas/
carpeta_script = Path(__file__).resolve().parent # __file__ es la ruta de este archivo código de python
pdf_path = str(carpeta_script.parent / "documentos_nestle" / "basesycondicionesnestle.pdf")
loader = PyPDFLoader(pdf_path)
documents = loader.load()

print(f"\nNúmero de páginas cargadas desde el PDF: {len(documents)}")
print("Ejemplo de contenido (primeros 500 caracteres de la primera página)\n")
print(documents[0].page_content[:500], "...")

# Definimos el text-splitter. Es la herramienta de corte de los CHUNKS 
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, # tamaño aproximado de cada fragmento en caracteres
    chunk_overlap=200, # solapamiento entre fragmentos para no perder contexto
    add_start_index=True # Guarda la posición donde empieza el texto en los metadatos de cada fragmento
)

#Cortamos con text-splitter. Convierte documentos en CHUNKS más pequeños
my_splits = text_splitter.split_documents(documents) #my_splits contiene una lista de objetos. Cada objeto tiene page_content(el texto del chunk), metadata (source(ruta Pdf), page(n página), start_index)

print(f"\nEl PDF se dividió en {len(my_splits)} fragmentos (chunks).")
print("Ejemplo de fragmento:\n")
print(my_splits[0].page_content[:500], "...")

# Crear el modelo de embeddings de OpenAI
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small", api_key=api_key
)

#Crear el vector store con Chroma 
persist_directory = str(carpeta_script / "db_nestle_langchain")
vector_store = Chroma(
    collection_name="nestle_collection", 
    embedding_function=embeddings,
    persist_directory=persist_directory
)

#Indexa y vectoriza cada fragmento y lo guarda a la base vectorial Chroma
#Por cada chunk guarda: su nuevo vector, su texto fragmento original, sus metadatos y su ID
#Y document_ids recibe una lista de ID (tipo string), uno por cada chunk.
document_ids = vector_store.add_documents(my_splits)

print (f"\nSe indexaron {len(document_ids)} fragmentos en Chroma.")
print (f"La base vectorial se guardó en la carpeta: {persist_directory}")

#Configurar un retriever a partir del vector store
#retriever recibe un objeto más cómodo
#retrieve significa buscar y traer
retriever = vector_store.as_retriever(
    search_kwargs={"k": 4} # devuelve los nº k chunks más parecidos a la pregunta
)
print("\nRetriever creado correctamente.")

#Definimos el modelo de lenguaje
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.1, # respuestas más objetivas, menos imaginativas
    api_key= api_key
)

#Configuramos el prompt del modelo de lenguaje
# Prompt al modelo LLM con su rol, idioma, longitud de respuesta, no inventar
template = """
Eres un asistente especializado en términos y condiciones de consumo masivo de promociones de productos Nestlé en canal moderno / autoservicio.
Usa exclusivamente la información del contexto para responder en español latinoamericano y un máximo de 3-4 párrafos.
Si la pregunta no se puede responder con el contexto, dí claramente que la información no está en el documento.
Pregunta del usuario:
{question}
Contexto:
{context}
"""
prompt = ChatPromptTemplate.from_template(template)


# Reducimos ruido para usar solo el contexto necesario al LLM para ahorrar tokens

# Usando esta función solo permanecen los 4 fragmentos de texto, separados por lineas en blanco.
# Descarta doc.metadata y doc.id
def formatear_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs) #Unimos los textos

#Definimos la cadena RAG (Retrieve + Generate)
# 
rag_chain = (
    {
         "question": RunnablePassthrough(),
         "context": retriever | formatear_docs, # Devuelve los 4 fragmentos mas parecidos semanticamente a la pregunta.
    }
    | prompt # armamos el mensaje para el modelo
    | llm # llamamos al modelo de chat
)

print("\nCadena RAG construida correctamente.")

#Probar la cadena RAG
pregunta = (
"Según las bases de la promoción Ofertas de Hoy con Inés Básicos,"  
"¿en qué situaciones un participante queda descalificado o se le anula su participación en la promoción?"
)
respuesta = rag_chain.invoke(pregunta)
print("Pregunta:")
print(pregunta)
print("\nRespuesta generada por el modelo:")
print(respuesta.content) #Devuelve en lenguaje natural la respuesta usando los 4 resultados más cercanos a la pregunta.

# Opcional - Inspeccionar los fragmentos recuperados
print("\nPregunta de prueba:")
print(pregunta)
print("\nFragmentos recuperados:\n")

docs_relevantes = retriever.invoke(pregunta) # retriever viene del paso donde hicimos vector_store.as_retriever()
print(f"Se recuperaron {len(docs_relevantes)} fragmentos.\n")

for i, doc in enumerate(docs_relevantes, start=1):
    print(f"--- Fragmento {i} ---")
    # Mostramos solo los primeros 500 caracteres para que no sea tan largo
    print(doc.page_content[:500], "...\n")
    # Si quieres, también puedes mostrar metadatos como la página
    # print("Metadata:", doc.metadata)