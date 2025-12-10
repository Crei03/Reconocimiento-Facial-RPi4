# Documentación de Endpoints - Sistema de Reconocimiento Facial RPi4

## Información General
- **API Principal**: Puerto `5000` (rpi_api.py)
- **API Dashboard**: Puerto `5001` (dashboard_api.py)

---

## API Principal (Puerto 5000)

### 1. **Registrar Usuario**
- **Ruta**: `/register`
- **Método**: `POST`
- **Descripción**: Registra un nuevo usuario con su foto de referencia facial
- **Parámetros esperados**:
  - `username` (form): Nombre de usuario
  - `phone_number` (form): Número de teléfono del usuario
  - `photo` (file): Archivo de imagen (JPG/PNG) con el rostro del usuario
- **Validaciones**:
  - Detecta el rostro en la imagen usando MTCNN
  - Extrae y redimensiona el rostro a 150x200 píxeles
  - Verifica que el usuario no exista previamente
- **Respuestas**:
  - `201 Created`: `{"message": "Usuario {username} registrado.", "user_id": id}`
  - `400 Bad Request`: `{"error": "Datos incompletos"}`
  - `400 Bad Request`: `{"error": "No se pudo leer la imagen. Verifica el formato o la ruta."}`
  - `400 Bad Request`: `{"error": "No se detectó ningún rostro en la imagen"}`
  - `409 Conflict`: `{"error": "El usuario ya existe"}`
  - `500 Internal Server Error`: `{"error": "Error al procesar la imagen: {error}"}`

---

### 2. **Desbloqueo por Rostro**
- **Ruta**: `/unlock`
- **Método**: `POST`
- **Descripción**: Intenta desbloquear el sistema comparando el rostro capturado con el de referencia
- **Parámetros esperados**:
  - `username` (form): Nombre de usuario registrado
  - `photo` (file): Archivo de imagen con el rostro para comparación
- **Lógica**:
  - Compara el rostro usando algoritmo ORB (similarity > 0.95)
  - Registra intentos fallidos (máximo 3)
  - Valida horario permitido (08:00 - 20:00)
  - Bloquea el sistema después de 3 intentos fallidos
  - Envía notificación por WhatsApp con PIN de desbloqueo
- **Respuestas**:
  - `200 OK`: `{"message": "Acceso concedido"}`
  - `400 Bad Request`: `{"error": "Faltan datos"}`
  - `401 Unauthorized`: `{"error": "Acceso denegado", "intentos restantes": n}`
  - `403 Forbidden`: `{"error": "Sistema bloqueado para este usuario."}`
  - `403 Forbidden`: `{"error": "Máximos intentos alcanzados. Sistema bloqueado."}`
  - `404 Not Found`: `{"error": "Usuario no encontrado"}`

---

### 3. **Verificar PIN de Desbloqueo**
- **Ruta**: `/verify-pin`
- **Método**: `POST`
- **Descripción**: Verifica el PIN de desbloqueo después de múltiples intentos fallidos
- **Parámetros esperados**:
  - `username` (JSON): Nombre de usuario
  - `pin` (JSON): Código PIN de 6 dígitos enviado por WhatsApp
- **Respuestas**:
  - `200 OK`: `{"message": "Sistema desbloqueado con éxito."}`
  - `400 Bad Request`: `{"error": "Se requiere 'username' y 'pin'"}`
  - `401 Unauthorized`: `{"error": "PIN incorrecto"}`

---

### 4. **Servir Archivos Subidos**
- **Ruta**: `/uploads/<path:filename>`
- **Método**: `GET`
- **Descripción**: Sirve las fotos almacenadas (referencias e intentos)
- **Ejemplos de acceso**:
  - `/uploads/reference_photos/usuario_1702200000.jpg`
  - `/uploads/attempt_photos/attempt_usuario_1702200100.jpg`
- **Respuestas**:
  - `200 OK`: Archivo de imagen
  - `404 Not Found`: Archivo no encontrado

---

## API Dashboard (Puerto 5001)

### 1. **Obtener Estado del Sistema**
- **Ruta**: `/status`
- **Método**: `GET`
- **Descripción**: Devuelve el estado actual del sistema y el último desbloqueo exitoso
- **Parámetros**: Ninguno
- **Respuestas**:
  - `200 OK`: 
    ```json
    {
      "last_successful_unlock": {
        "user": "nombre_usuario",
        "time": "2025-12-10 14:30:45"
      }
    }
    ```

---

### 2. **Obtener Datos de Intentos de Desbloqueo**
- **Ruta**: `/unlock-data`
- **Método**: `GET`
- **Descripción**: Devuelve datos de intentos para gráficos en el dashboard
- **Parámetros esperados**:
  - `filter` (query): Tipo de filtro (valores válidos: `all`, `successful`, `failed`)
    - `all`: Todos los intentos
    - `successful`: Solo intentos exitosos
    - `failed`: Solo intentos fallidos
- **Respuestas**:
  - `200 OK`: Datos estructurados para gráficos
  - `400 Bad Request`: `{"error": "Filtro no válido"}`

---

### 3. **Servir Dashboard Web**
- **Ruta**: `/` y `/<path:path>`
- **Método**: `GET`
- **Descripción**: Sirve la interfaz web del dashboard
- **Parámetros**: Ninguno
- **Respuestas**:
  - `200 OK`: Página HTML del dashboard
  - `404 Not Found`: Archivo no encontrado

---

## Tabla Resumen

| Endpoint | Método | Propósito | Puerto |
|----------|--------|-----------|--------|
| `/register` | POST | Registrar nuevo usuario | 5000 |
| `/unlock` | POST | Desbloquear por reconocimiento facial | 5000 |
| `/verify-pin` | POST | Verificar PIN de desbloqueo | 5000 |
| `/uploads/<filename>` | GET | Servir archivos de fotos | 5000 |
| `/status` | GET | Obtener estado del sistema | 5001 |
| `/unlock-data` | GET | Obtener datos de intentos | 5001 |
| `/` | GET | Servir dashboard web | 5001 |

---

## Notas de Configuración

- **Variables de entorno requeridas**:
  - `ULTRAMSG_TOKEN`: Token de API de UltraMsg para WhatsApp
  - `ULTRAMSG_INSTANCE`: ID de instancia de UltraMsg

- **Directorio de uploads**:
  - Raíz: `Reconocimiento-Facial-RPi4/uploads/`
  - Fotos de referencia: `uploads/reference_photos/`
  - Fotos de intentos: `uploads/attempt_photos/`

- **Base de datos**:
  - Ubicación: `Reconocimiento-Facial-RPi4/Database/facial_recognition.db`
  - SQLite 3

- **Horario permitido de desbloqueos**: 08:00 - 20:00

- **Máximo de intentos fallidos**: 3 (genera bloqueo con PIN)
