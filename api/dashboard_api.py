from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from api.database import get_last_successful_unlock, get_unlock_attempts
import json

app = Flask(__name__)
CORS(app)  # Habilitar CORS para todas las rutas

# ---------------- Rutas de la API del Dashboard ----------------
@app.route('/status', methods=['GET'])
def get_status():
    """
    Devuelve el último usuario que desbloqueó con éxito la puerta.
    """
    last_unlock = get_last_successful_unlock()
    
    response = {
        "last_successful_unlock": {
            "user": last_unlock['username'] if last_unlock else "N/A",
            "time": last_unlock['timestamp'] if last_unlock else "N/A"
        }
    }
    return jsonify(response)

@app.route('/unlock-data', methods=['GET'])
def get_chart_data():
    """
    Devuelve los datos para el gráfico de intentos de desbloqueo.
    Acepta un parámetro 'filter' (all, successful, failed).
    """
    filter_type = request.args.get('filter', 'all')
    
    if filter_type not in ['all', 'successful', 'failed']:
        return jsonify({"error": "Filtro no válido"}), 400
        
    chart_data = get_unlock_attempts(filter_type)
    
    return jsonify(chart_data)

# ---------------- Rutas para servir el Dashboard Web ----------------
@app.route('/')
def serve_dashboard():
    """Sirve la página principal del dashboard."""
    return send_from_directory('../../dashboard_RFRPi4', 'index.html')

@app.route('/<path:path>')
def serve_static_files(path):
    """Sirve los archivos estáticos (CSS, JS, imágenes) del dashboard."""
    return send_from_directory('../../dashboard_RFRPi4', path)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True) # Usar un puerto diferente
