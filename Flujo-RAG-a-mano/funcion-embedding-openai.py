import os
import chromadb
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

# Paso 1 — Crear el directorio para la base vectorial generada con OpenAI
PERSIST_DIR_OPENAI = "./db_chroma_banco_andino_openai"
os.makedirs(PERSIST_DIR_OPENAI, exist_ok=True)

print("Carpeta de persistencia (OpenAI):", os.path.abspath(PERSIST_DIR_OPENAI))

#Paso 2 - Crear cliente persistencia de Chroma para esta base
client_chroma = chromadb.PersistentClient(path=PERSIST_DIR_OPENAI)

# Colección específica para estos embeddings de OpenAI
collection_chroma = client_chroma.get_or_create_collection(
    name="banco_andino_openai"
)

# Paso 4 - Función para generar embeddings usando OpenAI
# Cada vez que se llama a la función embed_openai tiene un coste económico

def embed_openai(textos):
    response = client_openai.embeddings.create(
        input=textos,
        model="text-embedding-3-small"
    )
    return [item.embedding for item in response.data]

# Lista de Diccionario de datos
documentos_banco_andino = [
    {
        "id": "consumo_clasico",
        "texto": """
Crédito de consumo clásico dirigido a personas asalariadas con al menos 12 meses de estabilidad laboral.
Monto: USD 1,000 a 10,000. Plazo: 6 a 36 meses.
La cuota mensual no debe superar el 35% del ingreso neto del cliente.
"""
    },
    {
        "id": "nomina_convenio",
        "texto": """
Crédito con descuento por nómina para empleados de empresas con convenio vigente con el banco.
No requiere codeudor. Antigüedad mínima: 6 meses.
Monto máximo: hasta 8 veces el salario neto mensual.
El pago se realiza vía deducción automática en planilla.
"""
    },
    {
        "id": "hipotecario_primera_vivienda",
        "texto": """
Crédito hipotecario para primera vivienda.
Financia hasta el 80% del valor de tasación del inmueble. Plazo hasta 20 años.
Requisitos: enganche mínimo del 20%, sin registros negativos en los últimos 24 meses.
Las obligaciones mensuales totales (incluida la hipoteca) no deben superar el 40% del ingreso familiar neto.
"""
    },
    {
        "id": "pyme_capital_trabajo",
        "texto": """
Crédito PYME Capital de Trabajo para empresas con al menos 2 años de operación formal.
Montos desde USD 5,000 hasta USD 200,000. Plazo hasta 24 meses.
Requiere estados financieros, flujo de caja proyectado y, según el riesgo, garantías reales o fideicomisos.
"""
    },
    {
        "id": "politica_riesgo_general",
        "texto": """
Política general de riesgo de crédito.
Se evalúan estabilidad laboral o del negocio, nivel de endeudamiento, score interno y externo,
y comportamiento histórico con el banco.
Solicitudes con endeudamiento total superior al 45% del ingreso neto se consideran solo de forma excepcional.
No se aprueban créditos con moras activas mayores a 90 días al momento de la evaluación.
"""
    },
]

# Construir un diccionario de cada key de la lista de diccionario
docs_banco_andino = {
    "ids": [d["id"] for d in documentos_banco_andino],
    "documents": [d["texto"] for d in documentos_banco_andino]
}

# Función imprimir resultados
def imprimir_resultados(results, titulo="Resultados"):
    print("="*90)
    print(titulo)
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
embeddings_docs = embed_openai(docs_banco_andino["documents"]) #Tiene un coste económico

print("Documentos: ", len(docs_banco_andino["documents"]))
print("Embeddings generados:", len(embeddings_docs))
print("Dimensión de embedding:", len(embeddings_docs[0]))

# Insertar documentos + embeddings OpenAI en Chroma
collection_chroma.upsert(
    ids=docs_banco_andino["ids"],
    documents=docs_banco_andino["documents"],
    embeddings=embeddings_docs,
)
print("Documentos almacenados en Chroma con embeddings de OpenAI.")

#  Pregunta de prueba (usted puede cambiarla)
pregunta = "¿Cuál es el monto máximo que puedo solicitar con descuento por nómina?"

embedding_pregunta = embed_openai([pregunta])[0] # Embedding por OpenAI Tiene un coste económico

# La respuesta la da ChromaDB
resultado_chroma = collection_chroma.query(
    query_embeddings=[embedding_pregunta],
    n_results=3
)
imprimir_resultados(resultado_chroma)