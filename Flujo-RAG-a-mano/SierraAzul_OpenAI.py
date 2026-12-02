import os
import chromadb
from chromadb.utils import embedding_functions #Modelos de embedding propios de Chroma
from openai import OpenAI
from dotenv import dotenv_values # Usa el archivo .env para cargar keys y variables de entorno

# Configurar el cliente de OpenAI
config = dotenv_values(interpolate=False)
api_key = config.get("OPENAI_API_KEY")

if api_key:
    print("✅ API key cargada desde el archivo .env. (No la compartas con nadie).")
    client_openai = OpenAI(api_key=api_key)    
else:
    print("❌ No se encontró la API key. Pegala en el archivo .env como OPENAI_API_KEY=...")

# Paso — Crear el directorio para la base vectorial embeddings Chroma (sin openai)
PERSIST_DIR_SIN_OPENAI = "./db_chroma_sierra_azul_sin_openai"
os.makedirs(PERSIST_DIR_SIN_OPENAI, exist_ok=True)
print("Carpeta de persistencia (Sin OpenAI):", os.path.abspath(PERSIST_DIR_SIN_OPENAI))
#Paso  - Crear cliente persistencia de Chromadb sin embeddings OpenAi
client_chroma_sin_openai = chromadb.PersistentClient(path=PERSIST_DIR_SIN_OPENAI)

# Modelo de Embeddings por defecto de Chroma
default_ef = embedding_functions.DefaultEmbeddingFunction()

# Colección específica para estos embeddings SIN OpenAI
collection_chroma_sin_openai = client_chroma_sin_openai.get_or_create_collection(
    name="sierra_azul",
    embedding_function=default_ef

)


#Crear el directorio para la base vectorial embeddings con OpenAI
PERSIST_DIR_OPENAI = "./db_chroma_sierra_azul_openai"
os.makedirs(PERSIST_DIR_OPENAI, exist_ok=True)
print("Carpeta de persistencia (OpenAI):", os.path.abspath(PERSIST_DIR_OPENAI))
#Crear cliente persistencia de Chroma CON embedding OpenAI
client_chroma_con_openai = chromadb.PersistentClient(path=PERSIST_DIR_OPENAI)
#Colección específica para estos embeddings de OpenAI
collection_chroma_con_openai = client_chroma_con_openai.get_or_create_collection(
    name="sierra_azul"
)

# Ver como se crean los embedding solo con Chroma sin openAI


# Paso 4 - Función para generar embeddings usando OpenAI
# Cada vez que se llama a la función embed_openai tiene un coste económico
def embed_openai(textos):
        response = client_openai.embeddings.create(
            input=textos,
            model="text-embedding-3-small"
        )
        return [item.embedding for item in response.data]

def send_query(pregunta, type):
    response = None
    if type == "sin OpenAI":
        response = collection_chroma_sin_openai.query(
            query_texts=[pregunta], 
            n_results=3)
        
    elif type =="con OpenAI":
        embedding_pregunta = embed_openai([pregunta])[0]
        response = collection_chroma_con_openai.query(
            query_embeddings=[embedding_pregunta],
            n_results=3
        )
    imprimir_resultados(response, pregunta, type)


# Lista de Diccionario de datos
documentos_sierra_azul = [
    {
        "id": "descuentos_autoservicio",
        "texto": """
Política de descuentos para canal autoservicio (supermercados y grandes cadenas).
Descuento base: 8% sobre precio de lista para productos del portafolio estándar.
Se permite llegar hasta 12% en negociaciones anuales con compromiso de volumen.
Los descuentos adicionales deben estar ligados a exhibiciones especiales o puntas de góndola aprobadas por Trade Marketing.
"""
    },
    {
        "id": "descuentos_tradicional",
        "texto": """
Política de descuentos para canal tradicional (tiendas de barrio y misceláneas).
Descuento base: 5% sobre precio de lista para cajas surtidas.
Se permite hasta 7% si el cliente alcanza el volumen mínimo mensual definido por zona.
Los descuentos deben registrarse en el sistema como “descuento por volumen canal tradicional”.
"""
    },
    {
        "id": "descuentos_mayoristas",
        "texto": """
Política de descuentos para mayoristas y distribuidores regionales.
Descuento base: 10% sobre precio de lista para compra mínima de pallet completo.
Se puede llegar hasta 15% para clientes que superen el volumen trimestral pactado.
Todo descuento superior a 12% requiere aprobación de Finanzas y Dirección Comercial.
"""
    },
    {
        "id": "descuentos_cadenas_regionales",
        "texto": """
Política de descuentos para cadenas regionales de autoservicio.
Descuento base: 9% sobre precio de lista.
Se permite negociar hasta 14% cuando la cadena garantiza exclusividad de portafolio en ciertas categorías.
Los acuerdos deben formalizarse en contratos anuales con revisión de rentabilidad por SKU.
"""
    },
    {
        "id": "combos_multisabor",
        "texto": """
Lineamientos para combos y promociones multisabor.
Los combos deben mezclar al menos 3 sabores de la misma familia de producto.
El descuento sobre el combo no debe superar el 10% del valor total de los productos individuales.
Los combos sólo aplican en canal tradicional y autoservicio, no en mayoristas.
"""
    },
    {
        "id": "lanzamientos_nuevos_productos",
        "texto": """
Política de precios y descuentos para lanzamientos.
Durante los primeros 3 meses, el precio de lanzamiento debe ser igual o mayor al precio de lista estándar.
Se permite un descuento promocional máximo del 5% para introducir el producto en cadenas clave.
Pasado el periodo de lanzamiento, los descuentos deben alinearse con la política del canal correspondiente.
"""
    },
    {
        "id": "lineamientos_generales_descuentos",
        "texto": """
Lineamientos generales de rentabilidad y control de descuentos.
Ningún cliente puede acumular más de 3 tipos de descuentos simultáneos sobre el mismo SKU.
El margen bruto mínimo después de descuentos debe ser del 18%.
Finanzas revisa trimestralmente la rentabilidad por cliente y puede bloquear esquemas no sostenibles.
"""
    }
]

# Construir un diccionario de cada key de la lista de diccionarios
docs_sierra_azul = {
        "ids": [d["id"] for d in documentos_sierra_azul],
    "documents": [d["texto"] for d in documentos_sierra_azul]
}

# Función imprimir resultados
def imprimir_resultados(results, titulo, type):
    print("="*90)
    print(type + titulo)
    print("="*90)
    # results['ids'], ['documents'], ['distances'] vienen anidados por consulta
    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    dists = results.get("distances", [[]])[0]

    for i, (rid, rdoc, rdist) in enumerate(zip(ids, docs, dists), start=1):
        print(f"Top {i} | ID: {rid:<28} | Distancia: {rdist:.4f}")
        snippet = (rdoc[:180] + "…") if len(rdoc) > 180 else rdoc
        print(f"       Snippet: {snippet}\n")

    print("Nota: menor distancia = mayor similitud semántica.")

# Generar embeddings de Todos los documentos con el modelo de OpenAI
embeddings_docs_openai = embed_openai(docs_sierra_azul["documents"]) #Tiene un coste económico
print("Documentos: ", len(docs_sierra_azul["documents"]))
print("Embeddings generados:", len(embeddings_docs_openai))
print("Dimensión de embedding:", len(embeddings_docs_openai[0]))

# Insertar documentos + embeddings por Defecto de Chroma en ChromaDB
collection_chroma_sin_openai.upsert(
    ids=docs_sierra_azul["ids"],
    documents=docs_sierra_azul["documents"]
)

# Insertar documentos + embeddings OpenAI en ChromaDB
collection_chroma_con_openai.upsert(
    ids=docs_sierra_azul["ids"],
    documents=docs_sierra_azul["documents"],
    embeddings=embeddings_docs_openai,
)
print("Documentos almacenados en Chroma con embeddings de OpenAI.")

# Preguntas
pregunta1 = "¿Qué descuento máximo puedo ofrecer a un mayorista en un pedido grande?"
#Sin OpenAI
send_query(pregunta1, "sin OpenAI" )
#Con OpenAI
send_query(pregunta1, "con OpenAI")

pregunta2 = "¿Puedo aplicar combos multisabor en el canal tradicional?"
#Sin OpenAI
send_query(pregunta2, "sin OpenAI" )
#Con OpenAI
send_query(pregunta2, "con OpenAI")

pregunta3 = "¿Qué restricciones tengo para descuentos en lanzamientos de nuevos productos?"
#Sin OpenAI
send_query(pregunta3, "sin OpenAI" )
#Con OpenAI
send_query(pregunta3, "con OpenAI")

pregunta4 = "¿Qué pasa si ofrezco un descuento muy alto a una cadena regional?"
#Sin OpenAI
send_query(pregunta4, "sin OpenAI" )
#Con OpenAI
send_query(pregunta4, "con OpenAI")