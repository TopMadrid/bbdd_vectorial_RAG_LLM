# SESIÓN: Creación de una colección y adición de documentos en Chroma DB
#
# En esta clase vamos a construir la parte "inferior" del flujo:
# nuestra primera base vectorial usando Chroma.
#
# Objetivo:
# - Crear un cliente de Chroma en modo local.
# - Crear una colección específica para las políticas de crédito del "Banco Andino".
# - Cargar varios textos (políticas reales simplificadas) dentro de esa colección.
#
# En la siguiente sesión usaremos esta colección para hacer búsquedas semánticas.


import chromadb #Base de datos vectorial para búsquedas semánticas
from dotenv import dotenv_values # Usa el archivo .env para cargar keys y variables de entorno
import matplotlib.pyplot as plt # Genera gráficas

config = dotenv_values(interpolate=False)
api_key = config.get("ANTHROPIC_API_KEY")   

if api_key:
    print("✅ API key cargada desde el archivo .env. (No la compartas con nadie).")     
else:
    print("❌ No se encontró la API key. Pegala en el archivo .env como ANTHROPIC_API_KEY=...")

# Cliente persistente: la base vectorial se guarda en disco, en la carpeta chroma_db/,
# y se conserva entre ejecuciones del script.
client = chromadb.PersistentClient(path="./chroma_db")
client

# PASO 2: Crear una colección para nuestras políticas de crédito.
collection = client.get_or_create_collection(
    name="banco_andino_politicas_credito", # Identificador de la colección
    metadata={"tema": "politicas_credito", "idioma": "es"} #Palabras clave para filtrar la colección en el futuro
)

# PASO 3: Definir los documentos que vamos a guardar en la colección.
# Lista de diccionario

documentos_banco_andino = [
    {
        "id": "consumo_clasico",
        "texto": """
Crédito de consumo clásico dirigido a personas asalariadas con al menos 12 meses de estabilidad laboral.
Monto: USD 1,000 a 10,000. Plazo: 6 a 36 meses.
Requisitos: comprobante de ingresos, sin mora mayor a 30 días en los últimos 12 meses.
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

# PASO 4: Preparar las listas de IDs y textos.
# Añadir las listas de ids y texts a la colección de Chroma.
# Se realiza embedding de los datos en Chroma se guardan los vectores resultantes junto con los textos originales.
# upsert: si el ID no existe lo crea; si ya existe lo actualiza. Así no se duplican
# los documentos aunque el script se ejecute varias veces.

ids = [doc["id"] for doc in documentos_banco_andino] # Crea una lista de IDs a partir de lista diccionario
texts = [doc["texto"] for doc in documentos_banco_andino]
collection.upsert(
    ids=ids,
    documents=texts 
) 
print("✅ Documentos añadidos/actualizados en la colección.")
print("Total de documentos en la colección:", collection.count())

# PASO 5 (opcional): Echar un vistazo a lo que hay en la colección.
print("Los 10 elementos max. de la colección:")
print(collection.peek()) # devuelve una muestra de max. 10 documentos almacenados.

# PASO 6: Consulta por similitud y visualización de resultados
# Método para imprimir los resultados de la búsqueda de manera legible.
def imprimir_resultados(resultados, titulo="Resultados"):
    docs   = resultados.get("documents", [[]])[0] # Es una lista de listas, por eso el [0] para acceder a la primera lista
    ids    = resultados.get("ids", [[]])[0]
    dists  = resultados.get("distances", [[]])[0]

    print("\n" + "="*90)
    print(titulo)
    print("="*90)

    if not docs:
        print("Sin resultados.")
        return # Sale de la función si no hay resultados

    for rank, (doc_id, doc_texto, dist) in enumerate(zip(ids, docs, dists), start=1):
        snippet = doc_texto.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:220] + "…"
        print(f"Top {rank} | ID: {doc_id:<26} | Distancia: {dist:.4f}")
        print(f"       Snippet: {snippet}\n")
    print("Nota: menor distancia = mayor similitud semántica entre consulta y respuesta de Chroma. (1-coseno de similitud)")

#6A Consulta RELACIONADA (banca): cuota máxima sobre ingreso
consulta_rel_1 = "¿Cual es el porcentaje máximo del ingreso que puede destinarse a la cuota mensual?"

res_rel_1 = collection.query(
    query_texts=[consulta_rel_1], #Chroma convierte el texto consulta a un embedding vectorial y la compara con los vectores de la colección
    n_results=3 #Número de resultados a devolver por Chroma.
)
imprimir_resultados(res_rel_1, titulo="(6A) Consulta relacionada - Cuota máxima vs. ingreso")


# 6B. Segunda RELACIONADA (banca): monto máximo por nómina
consulta_rel_2 = "¿Cuál es el monto máximo que puedo solicitar con descuento por nómina?"

res_rel_2 = collection.query(
    query_texts=[consulta_rel_2],
    n_results=3
)
imprimir_resultados(res_rel_2, titulo="(6B) Consulta relacionada — Monto máximo por nómina")

# 6C. NO RELACIONADA (retail): fuera de dominio
consulta_off = "¿Cuántas unidades de zapatillas vendimos en la tienda el mes pasado?"

res_off = collection.query(
    query_texts=[consulta_off],
    n_results=3
)
imprimir_resultados(res_off, titulo="(6C) Consulta no relacionada — Retail")

# 6D. (Opcional) Mini visualización: comparar distancias entre las tres consultas

def plot_distancias(res_rel_1, res_rel_2, res_off): 
    try:

        d1 = res_rel_1["distances"][0]
        d2 = res_rel_2["distances"][0]
        d3 = res_off["distances"][0]

        plt.figure()
        plt.title("Comparación de distancias — 2 relacionadas vs. 1 no relacionada")
        plt.plot(range(1, len(d1)+1), d1, marker="o", label="Relacionada (cuota máx.)")
        plt.plot(range(1, len(d2)+1), d2, marker="o", label="Relacionada (monto máx. nómina)")
        plt.plot(range(1, len(d3)+1), d3, marker="o", label="No relacionada (retail)")
        
        # Etiquetas del eje X personalizadas
        plt.xticks([1, 2, 3], ["Top 1", "Top 2", "Top 3"])
        
        plt.xlabel("Rank del resultado")
        plt.ylabel("Distancia (menor = más similar)")
        plt.legend()
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print("Visualización no disponible:", e)

plot_distancias(res_rel_1, res_rel_2, res_off)

