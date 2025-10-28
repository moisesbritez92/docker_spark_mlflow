# Imagen base con Python y Java (necesario para Spark)
FROM openjdk:17-slim

# Instalar dependencias básicas
RUN apt-get update && apt-get install -y python3 python3-pip wget procps && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Instalar PySpark, MLflow y librerías
COPY requirements.txt /tmp/
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt && \
    pip3 install --no-cache-dir notebook

# Crear carpeta de trabajo
WORKDIR /app

# Copiar tu código al contenedor
COPY app/ /app/

# Exponer puertos del MLflow UI y Jupyter Notebook
EXPOSE 5252 8888

# Comando por defecto (bash para uso interactivo)
CMD ["/bin/bash"]
