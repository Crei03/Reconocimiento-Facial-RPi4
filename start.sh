#!/bin/bash
# Script para iniciar el sistema de reconocimiento facial desde la terminal

# Obtener la ruta del directorio del script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Activar entorno virtual
echo "Activando entorno virtual..."
source "$SCRIPT_DIR/../.venv/bin/activate"

# Cambiar al directorio del proyecto
cd "$SCRIPT_DIR"

# Ejecutar el script Python
echo "Iniciando sistema..."
python3 start_system.py
