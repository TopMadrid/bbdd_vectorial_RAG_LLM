import os
from pathlib import Path # Para que la ruta se construya a partir de la ubicación del propio script
import ast
import pandas as pd
import numpy as np

# MOVIES_PATH = "db_movies_raw/movies_metadata.csv"
TARGET_LANGUAGE = "es"
MIN_YEAR = 2010

# Ruta local del csv movies
carpeta_script = Path(__file__).resolve().parent # __file__ es la ruta de este archivo código de python
PDF_PATH = str(carpeta_script.parent / "db_movies_raw" / "movies_metadata.csv")

# Cargamos el CSV original
movies_raw = pd.read_csv(PDF_PATH, low_memory=False)
print("Número de filas originales:", len(movies_raw))
print("Columnas disponibles:")
print(movies_raw.columns.tolist())

# Filtramos las columnas de interés
cols_interes = [
    "id",
    "title",
    "original_title",
    "overview",
    "original_language",
    "release_date",
    "adult",
    "genres",
    "production_companies",
    "production_countries",
    "popularity",
    "runtime",
    "vote_average",
    "vote_count",
]
movies = movies_raw[cols_interes].copy()

print("\nVista rápida de las primeras filas:")
print(movies.head())

# Filtrar idioma, año, contenido adulto y filas sin sinopsis

# Filtramos por idioma original
movies = movies[movies["original_language"] == TARGET_LANGUAGE]
print(f"\nNúmero de filas tras filtrar por idioma '{TARGET_LANGUAGE}':", len(movies))

# Convertimos la columna release_date a tipo datetime64 2012-05-18 00:00:00
movies["release_date"] = pd.to_datetime( 
    movies["release_date"],
    errors="coerce" #Los valores que no se puedan convertir a fecha se marcarán como NaT (Not a Time) en lugar de generar un error
)

# Filtrado por año
movies["year"] = movies["release_date"].dt.year # Crea una nueva columna con el año de la fecha de lanzamiento
movies = movies[movies["year"] >= MIN_YEAR] # Recorre todas las filas y toma las TRUE (cumple la condición) y descarta las FALSE (no cumple la condición)
print(f"\nNúmero de filas tras filtrar por año '{MIN_YEAR}':", len(movies))

# Filtrar contenido adulto
# Convertimos el texto "True"/"False" en booleanos reales; cualquier otro valor (filas corruptas o vacías) queda como NaN
movies["adult"] = movies["adult"].map({"True": True, "False": False})
movies = movies[movies["adult"].eq(False)].copy()  # Solo no adultas; descarta True y NaN
movies["adult"] = movies["adult"].astype(bool)     # Solo quedan las booleanas False, Y convertimos a tipo bool
print(f"\nNúmero de filas tras filtrar por Adulto igual a False:", len(movies))

# Eliminar filas sin overview (sinopsis)
movies["overview"] = movies["overview"].fillna("").astype(str) # Reemplaza los valores NaN por una cadena vacía y convierte la columna a tipo str
movies = movies[movies["overview"].str.strip() != ""] # Elimina las filas donde la sinopsis es una cadena vacía (después de eliminar espacios en blanco)
print(f"\nNúmero de filas tras eliminar filas sin sinopsis:", len(movies))

# 3.5 – Resetear índice para que sea consecutivo y limpio (0, 1, 2, …). Al usar filtros, el índice original se mantiene y puede haber huecos.
movies = movies.reset_index(drop=True)

# Función para convertir (parsear) la cadena de lista de diccionarios en una lista de clave name
def parse_name_list(value):
    """
    Convierte una cadena con lista de diccionarios
    (ej. "[{'id': 16, 'name': 'Animation'}, {'id': 35, 'name': 'Comedy'}, ...]")
    en una lista de nombres: ["Animation", "Comedy", ...]
    """
    if pd.isna(value) or value == "":
        return []
    try:
        data = ast.literal_eval(value) # Convierte la cadena de la columna en un objeto de Python (lista de diccionarios)
        if isinstance(data, list):
            return [d.get("name", "").strip() for d in data if isinstance(d, dict)]
        else:
            return []
    except (ValueError, SyntaxError):
        return []

# Aplicamos a las columnas relevantes
movies["genres_list"] = movies["genres"].apply(parse_name_list)
movies["companies_list"] = movies["production_companies"].apply(parse_name_list)
movies["countries_list"] = movies["production_countries"].apply(parse_name_list)

print("Ejemplo de géneros, compañías y países procesados:")
print(movies[["title", "genres_list", "companies_list", "countries_list"]].head())

# Construir el texto a vectorizar y preparar los Document
# Cada película será un documentos con: 
# Contenido: título + géneros + paises + duración + sinopsis

def construir_texto(row):
    title = row["title"] or row["original_title"] or ""
    overview = row["overview"]
    genres = ", ".join(row["genres_list"]) if row["genres_list"] else "Sin género especificado"
    countries = ", ".join(row["countries_list"]) if row["countries_list"] else "País no especificado"
    runtime = row["runtime"] if not pd.isna(row["runtime"]) else "desconocida"
    year = int(row["year"]) if not pd.isna(row["year"]) else "año desconocido"
    
    texto = (
        f"Título: {title} ({year}). "
        f"Géneros: {genres}. "
        f"Países de producción: {countries}. "
        f"Duración: {runtime} minutos. "
        f"Sinopsis: {overview}"
    )
    return texto

movies["text_for_embedding"] = movies.apply(construir_texto, axis=1)

print("Ejemplo de texto a vectorizar:")
for i in range(3):
    print("\n--- Película", i+1, "---")
    print(movies["text_for_embedding"].loc[i][:400], "...")


# Metadatos: id, título, año, géneros, países, runtime, popularidad, rating, etc.
lista_metadatos = []

for _, row in movies.iterrows(): # Recorre las filas del DataFrame. _ es la etiqueta de índice. No la usamos
    metadata = {
        "id": str(row["id"]),
        "title": row["title"] or row["original_title"],
        "original_title": row["original_title"],
        "year": int(row["year"]) if not pd.isna(row["year"]) else None,
        "genres": row["genres_list"],
        "companies": row["companies_list"],
        "countries": row["countries_list"],
        "runtime": float(row["runtime"]) if not pd.isna(row["runtime"]) else None,
        "popularity": float(row["popularity"]) if not pd.isna(row["popularity"]) else None,
        "vote_average": float(row["vote_average"]) if not pd.isna(row["vote_average"]) else None,
        "vote_count": float(row["vote_count"]) if not pd.isna(row["vote_count"]) else None,
    }
    lista_metadatos.append(metadata)
# Creamos la columna 'metadata' con un diccionario por fila (la lista va en el mismo orden que las filas)
movies["metadata"] = lista_metadatos

# Los metadatos de la primera fila del DataFrame
print("\nEjemplo de la primera fila de la columna metadatadel DataFrame:")
print(movies["metadata"].iloc[0]) # Imprime el que está en primera posición del DataFrame. No confundir con el índice, que puede no ser 0 si se han filtrado filas antes.

# Guardamos el DataFrame preparado en disco para usarlo en otro script.
# Usamos Parquet: conserva tipos, fechas, listas y diccionarios (un CSV los convertiría en texto),
# es seguro de abrir y lo leen otras herramientas. Necesita la librería pyarrow.
carpeta_salida = carpeta_script.parent / "db_movies_procesadas"
carpeta_salida.mkdir(exist_ok=True)  # Crea la carpeta si no existe
RUTA_PARQUET = carpeta_salida / "movies_preparadas.parquet"
movies.to_parquet(RUTA_PARQUET, index=False)  # index=False: no guarda el índice (0, 1, 2...), no aporta nada
print(f"\nDataFrame guardado en: {RUTA_PARQUET} ({len(movies)} filas)")