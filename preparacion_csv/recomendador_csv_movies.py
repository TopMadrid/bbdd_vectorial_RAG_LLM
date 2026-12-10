from pathlib import Path # Para que la ruta se construya a partir de la ubicación del propio script
import numpy as np
import pandas as pd
from langchain_core.documents import Document

# Ruta del DataFrame guardado por preparacion_csv_movies.py (ejecutarlo antes que este script)
carpeta_script = Path(__file__).resolve().parent
RUTA_PARQUET = carpeta_script.parent / "db_movies_procesadas" / "movies_preparadas.parquet"

# Cargamos el DataFrame preparado
movies = pd.read_parquet(RUTA_PARQUET)
print("Filas cargadas:", len(movies))

# Al leer un Parquet, las listas vuelven como arrays de NumPy, también las que hay dentro de 'metadata'.
# Las convertimos otra vez en listas de Python, que es lo que esperan LangChain y las bases vectoriales.
def a_lista(valor):
    return valor.tolist() if isinstance(valor, np.ndarray) else valor

for columna in ["genres_list", "companies_list", "countries_list"]:
    movies[columna] = movies[columna].apply(a_lista)

movies["metadata"] = movies["metadata"].apply(
    lambda meta: {clave: a_lista(valor) for clave, valor in meta.items()}
)

print("Tipo de genres_list:", type(movies["genres_list"].iloc[0]))            # list
print("Tipo de genres en metadata:", type(movies["metadata"].iloc[0]["genres"]))  # list

# Creamos un Document de LangChain por película: contenido = texto a vectorizar y  metadatos = diccionario de la fila
# Forma corta llamada list comprehension: (comprensión de listas) que recorre las filas del DataFrame y crea un Document por cada fila. 
# documents = [
#     Document(page_content=texto, metadata=meta)
#     for texto, meta in zip(movies["text_for_embedding"], movies["metadata"]) # zip empareja
# ]

# Forma larga equivalente, más fácil de entender para principiantes:
documents = []                                        # 1. Lista vacía
for texto, meta in zip(movies["text_for_embedding"], movies["metadata"]):   # 2. Recorre las parejas
    doc = Document(page_content=texto, metadata=meta) # 3. Crea un Document con la pareja
    documents.append(doc)                             # 4. Lo añade a la lista


print(f"\nNúmero de documentos creados: {len(documents)}")
print("\nEjemplo del primer documento:")
print(documents[0].page_content[:400], "...")
print(documents[0].metadata)


