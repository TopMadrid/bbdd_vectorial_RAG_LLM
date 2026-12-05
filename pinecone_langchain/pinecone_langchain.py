from pinecone import Pinecone, ServerlessSpec
from dotenv import dotenv_values # Usa el archivo .env para cargar keys y variables de entorno

# Configurar el cliente de Pinecone
config = dotenv_values(interpolate=False)
pinecone_api_key = config.get("PINECONE_API_KEY")
if pinecone_api_key:
    print("✅ API key cargada desde el archivo .env. (No la compartas con nadie).")
  
else:
    print("❌ No se encontró la API key. Pegala en el archivo .env como PINECONE_API_KEY=...")

pc = Pinecone(api_key = pinecone_api_key )

# Crear un índice en pinecone
index_name = "indice-prueba"

if not pc.has_index(index_name):
    pc.create_index_for_model(
        name=index_name,
        cloud="aws",
        region="us-east-1",
        embed={
            "model":"llama-text-embed-v2", # embedding por defecto incluido gratis en Pinecone
            "field_map":{"text": "chunk_text"}
        }
    )

# Obtiene el objeto Index de Pinecone usando el host (copiado del Dashboard)
index = pc.Index(host="https://indice-prueba-wbimxqd.svc.aped-4627-b74a.pinecone.io")

#Inserta ("upsert") registros
index.upsert_records(
    namespace="clientes-ventas",
    records=[
        {
            "_id": "r1",
            "chunk_text": "El cliente menciona que el tiempo de entrega fue más rápido de lo esperado y quedó satisfecho.",
            "categoria": "satisfaccion_cliente",
        },
        {
            "_id": "r2",
            "chunk_text": "La tienda registró un aumento del 12% en ventas de productos premium durante este trimestre.",
            "categoria": "ventas",
        },
        {
            "_id": "r3",
            "chunk_text": "Un cliente expresó que el soporte técnico resolvió su problema en menos de 10 minutos.",
            "categoria": "soporte_tecnico",
        },
        {
            "_id": "r4",
            "chunk_text": "El producto tuvo una alta demanda en la región norte, superando las metas de ventas proyectadas.",
            "categoria": "demanda_regional",
        },
    ]
)

print("Registros insertados correctamente en Pinecone.")