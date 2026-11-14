import chromadb
from dotenv import dotenv_values

# Lee SOLO el archivo .env (en esta carpeta o en alguna superior), sin mirar
# las variables de entorno del sistema operativo.
config = dotenv_values(interpolate=False)
api_key = config.get("ANTHROPIC_API_KEY")

if api_key:
    print("✅ API key cargada desde el archivo .env. (No la compartas con nadie).")
else:
    print("❌ No se encontró la API key. Pegala en el archivo .env como ANTHROPIC_API_KEY=...")

client = chromadb.Client()
print("✅ Chroma inicializado correctamente en modo local.")
