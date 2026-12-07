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

# Función para convertir la cadena de lista de diccionarios en una lista de clave name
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