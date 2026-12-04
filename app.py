from flask import (
    Flask,
    render_template,
    request,
    redirect,
    session,
    jsonify,
    send_from_directory,
    send_file
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from flask_cors import CORS

import os
import cv2
import base64
import logging
import numpy as np
import sqlite3
import json
import gc
import io
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Font, PatternFill, Alignment

# ==========================================================
# CONFIGURACIÓN DE LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO
)

logger = logging.getLogger(__name__)


# ==========================================================
# IMPORTAR MÓDULOS DEL PROYECTO
# ==========================================================

import face_detector
import predict

from mensajes import obtener_mensaje


# ==========================================================
# CONFIGURACIÓN FLASK
# ==========================================================

app = Flask(__name__)

app.secret_key = os.getenv(
    "SECRET_KEY",
    "emocionesIA_segura_2026"
)

CORS(app)


# ==========================================================
# DIRECTORIO PRINCIPAL
# ==========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# ==========================================================
# BASE DE DATOS
# ==========================================================

if os.environ.get("RENDER"):

    DB_PATH = "/tmp/emotiscan.db"

else:

    DB_PATH = os.path.join(
        BASE_DIR,
        "emotiscan.db"
    )


# ==========================================================
# DIRECTORIOS
# ==========================================================

DEBUG_DIR = os.path.join(
    BASE_DIR,
    "debug_rostros"
)

ROSTROS_DIR = os.path.join(
    BASE_DIR,
    "rostros_detectados"
)


os.makedirs(
    DEBUG_DIR,
    exist_ok=True
)

os.makedirs(
    ROSTROS_DIR,
    exist_ok=True
)


# ==========================================================
# CONSEJOS
# ==========================================================

CONSEJOS = {

    "Enojo":
        "😡 Respira profundamente y cuenta hasta 10.",

    "Felicidad":
        "😊 ¡Qué bien! Disfruta este momento.",

    "Tristeza":
        "😢 Habla con alguien de confianza.",

    "Sorpresa":
        "😮 Tómate un momento para procesarlo.",

    "Neutral":
        "😐 Estás en equilibrio.",

    "Furia":
        "😡 Respira profundamente y cuenta hasta 10.",

    "Alegria":
        "😊 ¡Qué bien! Disfruta este momento."

}


# ==========================================================
# CONEXIÓN BASE DE DATOS
# ==========================================================

def get_db_connection():

    conn = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

    conn.row_factory = sqlite3.Row

    return conn

# ==========================================================
# FECHA Y HORA LOCAL DE COLOMBIA
# ==========================================================

def fecha_hora_colombia():
    return datetime.now(
        ZoneInfo("America/Bogota")
    ).strftime("%Y-%m-%d %H:%M:%S")

def convertir_a_hora_colombia(valor):
    """
    Convierte una fecha UTC de SQLite a hora de Colombia.
    No modifica el valor almacenado en la base de datos.
    """
    if not valor:
        return ""

    try:
        fecha = datetime.fromisoformat(str(valor))

        if fecha.tzinfo is None:
            fecha = fecha.replace(tzinfo=ZoneInfo("UTC"))

        fecha = fecha.astimezone(ZoneInfo("America/Bogota"))

        resultado = fecha.strftime("%d/%m/%Y - %I:%M:%S %p")

        return (
            resultado
            .replace("AM", "a. m.")
            .replace("PM", "p. m.")
        )

    except (ValueError, TypeError):
        return str(valor)

# ==========================================================
# INICIALIZAR BASE DE DATOS
# ==========================================================

def init_db():

    try:

        conn = get_db_connection()

        cursor = conn.cursor()

        # ==================================================
        # TABLA USUARIOS
        # ==================================================

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS usuarios (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                nombre TEXT,

                email TEXT UNIQUE,

                password TEXT NOT NULL,

                usuario TEXT UNIQUE,

                fecha_creacion
                    TIMESTAMP DEFAULT CURRENT_TIMESTAMP

            )
        """)

        # ==================================================
        # TABLA EMOCIONES
        # ==================================================

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS emociones (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                usuario_id INTEGER,

                usuario TEXT,

                emocion TEXT NOT NULL,

                confianza REAL DEFAULT 0,

                todas_emociones TEXT,

                mensaje TEXT,

                fecha
                    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                fecha_registro
                    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY(usuario_id)
                    REFERENCES usuarios(id)

            )
        """)

                # ==================================================
        # TABLA DE SESIONES DE ANÁLISIS
        # ==================================================

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sesiones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                usuario_id INTEGER,
                usuario TEXT,
                fecha_inicio TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                fecha_fin TIMESTAMP,
                estado TEXT DEFAULT 'activa',
                FOREIGN KEY(usuario_id) REFERENCES usuarios(id)
            )
        """)

        # ==================================================
        # MIGRACIÓN SEGURA DE LA TABLA EMOCIONES
        # ==================================================

        cursor.execute("PRAGMA table_info(emociones)")

        columnas = {
            fila["name"]
            for fila in cursor.fetchall()
        }

        if "sesion_id" not in columnas:
            cursor.execute("""
                ALTER TABLE emociones
                ADD COLUMN sesion_id INTEGER
            """)

        # ==================================================
        # ÍNDICE PARA CONSULTAR UNA SESIÓN RÁPIDAMENTE
        # ==================================================

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_emociones_sesion
            ON emociones(sesion_id)
        """)

        conn.commit()

        conn.close()

        logger.info(
            "✅ Base de datos inicializada correctamente"
        )

    except Exception as e:

        logger.exception(
            f"❌ Error inicializando base de datos: {e}"
        )


# ==========================================================
# COMPROBAR USUARIO AUTENTICADO
# ==========================================================

def usuario_autenticado():

    return (
        session.get("usuario_id")
        or session.get("user")
    )


# ==========================================================
# PÁGINA PRINCIPAL
# ==========================================================

@app.route("/")
def index():

    if usuario_autenticado():

        return redirect(
            "/inicio"
        )

    error = request.args.get(
        "error"
    )

    return render_template(
        "login.html",
        error=error
    )


# ==========================================================
# PÁGINA REGISTRO
# ==========================================================

@app.route(
    "/registro",
    methods=["GET"]
)
def registro_pagina():

    return render_template(
        "registro.html"
    )


# ==========================================================
# RUTA REGISTER
# ==========================================================

@app.route(
    "/register",
    methods=["GET"]
)
def register():

    return redirect(
        "/registro"
    )


# ==========================================================
# PROCESAR REGISTRO
# ==========================================================

@app.route(
    "/registro",
    methods=["POST"]
)
def registro():

    try:

        data = request.get_json(
            silent=True
        )

        if not data:

            return jsonify({

                "success": False,

                "error":
                    "No se recibieron datos"

            }), 400

        nombre = (
            data.get("nombre")
            or data.get("usuario")
        )

        email = data.get(
            "email"
        )

        password = data.get(
            "password"
        )

        # ==================================================
        # VALIDAR NOMBRE
        # ==================================================

        if not nombre:

            return jsonify({

                "success": False,

                "error":
                    "El nombre es obligatorio"

            }), 400

        # ==================================================
        # VALIDAR CONTRASEÑA
        # ==================================================

        if not password:

            return jsonify({

                "success": False,

                "error":
                    "La contraseña es obligatoria"

            }), 400

        # ==================================================
        # GENERAR HASH
        # ==================================================

        password_hash = generate_password_hash(
            password
        )

        # ==================================================
        # GUARDAR USUARIO
        # ==================================================

        conn = get_db_connection()

        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO usuarios
            (
                nombre,
                email,
                password,
                usuario
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                nombre,
                email if email else None,
                password_hash,
                nombre
            )
        )

        conn.commit()

        conn.close()

        logger.info(
            f"✅ Usuario registrado: {nombre}"
        )

        return jsonify({

            "success": True,

            "mensaje":
                "Registro exitoso. Ahora inicia sesión.",

            "redirect":
                "/login"

        })

    except sqlite3.IntegrityError:

        return jsonify({

            "success": False,

            "error":
                "El usuario o email ya está registrado"

        }), 400

    except Exception as e:

        logger.exception(
            f"❌ Error en registro: {e}"
        )

        return jsonify({

            "success": False,

            "error":
                "Error interno del servidor"

        }), 500


# ==========================================================
# REGISTRO FORMULARIO ANTIGUO
# ==========================================================

@app.route(
    "/guardar",
    methods=["POST"]
)
def guardar_usuario():

    try:

        usuario = request.form.get(
            "usuario"
        )

        password = request.form.get(
            "password"
        )

        if not usuario or not password:

            return (
                "❌ Usuario y contraseña son requeridos",
                400
            )

        password_hash = generate_password_hash(
            password
        )

        conn = get_db_connection()

        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO usuarios
            (
                usuario,
                nombre,
                password
            )
            VALUES (?, ?, ?)
            """,
            (
                usuario,
                usuario,
                password_hash
            )
        )

        conn.commit()

        conn.close()

        return redirect(
            "/"
        )

    except sqlite3.IntegrityError:

        return (
            "⚠️ El usuario ya existe. "
            "<a href='/registro'>Intentar de nuevo</a>"
        )

    except Exception as e:

        logger.exception(
            f"❌ Error registrando usuario: {e}"
        )

        return (
            "❌ Error interno",
            500
        )


# ==========================================================
# LOGIN - PÁGINA
# ==========================================================

@app.route(
    "/login",
    methods=["GET"]
)
def login_pagina():

    return render_template(
        "login.html"
    )


# ==========================================================
# LOGIN - PROCESAR
# ==========================================================

@app.route(
    "/login",
    methods=["POST"]
)
def login():

    try:

        # ==================================================
        # LOGIN MEDIANTE JSON
        # ==================================================

        if request.is_json:

            data = request.get_json(
                silent=True
            )

            if not data:

                return jsonify({

                    "success": False,

                    "error":
                        "No se recibieron datos"

                }), 400

            email = data.get(
                "email"
            )

            usuario = data.get(
                "usuario"
            )

            password = data.get(
                "password"
            )

            # ==================================================
            # VALIDAR CONTRASEÑA
            # ==================================================

            if not password:

                return jsonify({

                    "success": False,

                    "error":
                        "La contraseña es obligatoria"

                }), 400

            # ==================================================
            # CONECTAR BD
            # ==================================================

            conn = get_db_connection()

            cursor = conn.cursor()

            # ==================================================
            # BUSCAR POR EMAIL
            # ==================================================

            if email:

                cursor.execute(
                    """
                    SELECT
                        id,
                        nombre,
                        usuario,
                        email,
                        password
                    FROM usuarios
                    WHERE email = ?
                    """,
                    (email,)
                )

            # ==================================================
            # BUSCAR POR USUARIO
            # ==================================================

            elif usuario:

                cursor.execute(
                    """
                    SELECT
                        id,
                        nombre,
                        usuario,
                        email,
                        password
                    FROM usuarios
                    WHERE usuario = ?
                    """,
                    (usuario,)
                )

            else:

                conn.close()

                return jsonify({

                    "success": False,

                    "error":
                        "Debes ingresar usuario o email"

                }), 400

            resultado = cursor.fetchone()

            conn.close()

            # ==================================================
            # COMPROBAR SI EXISTE
            # ==================================================

            if resultado:

                password_guardada = (
                    resultado["password"]
                )

                password_correcta = False

                # ==================================================
                # COMPROBAR PASSWORD HASH
                # ==================================================

                try:

                    password_correcta = check_password_hash(
                        password_guardada,
                        password
                    )

                except Exception:

                    password_correcta = False

                # ==================================================
                # COMPATIBILIDAD PASSWORD ANTIGUA
                # ==================================================

                if not password_correcta:

                    if password_guardada == password:

                        password_correcta = True

                # ==================================================
                # LOGIN CORRECTO
                # ==================================================

                if password_correcta:

                    session.clear()

                    session["usuario_id"] = (
                        resultado["id"]
                    )

                    session["usuario_nombre"] = (
                        resultado["nombre"]
                        or resultado["usuario"]
                        or "Usuario"
                    )

                    session["user"] = (
                        resultado["usuario"]
                        or resultado["nombre"]
                        or "Usuario"
                    )

                    logger.info(
                        "✅ Login correcto"
                    )

                    return jsonify({

                        "success": True,

                        "nombre":
                            session["usuario_nombre"],

                        "redirect":
                            "/inicio"

                    })

            # ==================================================
            # CREDENCIALES INCORRECTAS
            # ==================================================

            return jsonify({

                "success": False,

                "error":
                    "Credenciales incorrectas"

            }), 401

        # ==================================================
        # LOGIN MEDIANTE FORMULARIO
        # ==================================================

        usuario = request.form.get(
            "usuario"
        )

        password = request.form.get(
            "password"
        )

        if not usuario or not password:

            return (
                "❌ Usuario y contraseña son requeridos",
                400
            )

        conn = get_db_connection()

        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT
                id,
                nombre,
                usuario,
                password
            FROM usuarios
            WHERE usuario = ?
            """,
            (usuario,)
        )

        resultado = cursor.fetchone()

        conn.close()

        # ==================================================
        # COMPROBAR USUARIO
        # ==================================================

        if resultado:

            password_guardada = (
                resultado["password"]
            )

            password_correcta = False

            # ==================================================
            # COMPROBAR HASH
            # ==================================================

            try:

                password_correcta = check_password_hash(
                    password_guardada,
                    password
                )

            except Exception:

                password_correcta = False

            # ==================================================
            # PASSWORD ANTIGUA
            # ==================================================

            if not password_correcta:

                if password_guardada == password:

                    password_correcta = True

            # ==================================================
            # LOGIN CORRECTO
            # ==================================================

            if password_correcta:

                session.clear()

                session["usuario_id"] = (
                    resultado["id"]
                )

                session["usuario_nombre"] = (
                    resultado["nombre"]
                    or resultado["usuario"]
                    or "Usuario"
                )

                session["user"] = (
                    resultado["usuario"]
                    or resultado["nombre"]
                    or "Usuario"
                )

                logger.info(
                    f"✅ Login correcto: {usuario}"
                )

                return redirect(
                    "/inicio"
                )

        # ==================================================
        # LOGIN INCORRECTO
        # ==================================================

        return redirect(
            "/?error=invalid"
        )

    except Exception as e:

        logger.exception(
            f"❌ Error en login: {e}"
        )

        if request.is_json:

            return jsonify({

                "success": False,

                "error":
                    "Error interno del servidor"

            }), 500

        return (
            "❌ Error interno del servidor",
            500
        )


# ==========================================================
# INICIO
# ==========================================================

@app.route("/inicio")
def inicio():

    if not usuario_autenticado():

        return redirect(
            "/login"
        )

    nombre = session.get(
        "usuario_nombre",
        session.get(
            "user",
            "Usuario"
        )
    )

    ahora = datetime.now()

    return render_template(

        "inicio.html",

        nombre=nombre,

        usuario=nombre,

        fecha=ahora.strftime(
            "%Y-%m-%d"
        ),

        hora=ahora.strftime(
            "%H:%M:%S"
        )

    )


# ==========================================================
# CÁMARA
# ==========================================================

@app.route("/camara")
def camara():

    if not usuario_autenticado():

        logger.warning(
            "⚠️ Intento de acceder a cámara sin login"
        )

        return redirect(
            "/login"
        )

    return render_template(
        "index.html"
    )


# ==========================================================
# FUNCIÓN ANALIZAR IMAGEN
# ==========================================================

def analizar_imagen(frame):

    if frame is None:

        raise ValueError(
            "Imagen inválida"
        )

    logger.info(
        f"📷 Imagen recibida: {frame.shape}"
    )

    # ======================================================
    # DETECTAR ROSTRO
    # ======================================================

    logger.info(
        "👤 Detectando rostro..."
    )

    rostro = face_detector.detectar_rostro(
        frame
    )

    if rostro is None:

        logger.warning(
            "⚠️ No se detectó ningún rostro"
        )

        return (
            None,
            0,
            {},
            "No se detectó ningún rostro"
        )

    logger.info(
        f"✅ Rostro detectado: {rostro.shape}"
    )

    # ======================================================
    # GUARDAR ROSTRO
    # ======================================================

    try:

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        rostro_path = os.path.join(
            ROSTROS_DIR,
            f"rostro_{timestamp}.jpg"
        )

        cv2.imwrite(
            rostro_path,
            rostro
        )

        logger.info(
            f"💾 Rostro guardado: {rostro_path}"
        )

    except Exception as e:

        logger.warning(
            f"⚠️ No se pudo guardar rostro: {e}"
        )

    # ======================================================
    # PREDICCIÓN
    # ======================================================

    logger.info(
        "🧠 PREDICIENDO EMOCIÓN..."
    )

    resultado = predict.predecir(
        rostro
    )

    # ======================================================
    # RESULTADO
    # ======================================================

    if isinstance(
        resultado,
        (tuple, list)
    ):

        if len(resultado) == 4:

            emocion = resultado[0]

            confianza = resultado[1]

            todas = resultado[2]

            consejo = resultado[3]

        elif len(resultado) == 3:

            emocion = resultado[0]

            confianza = resultado[1]

            todas = resultado[2]

            consejo = CONSEJOS.get(
                emocion,
                "Cuida de ti mismo."
            )

        else:

            raise ValueError(
                "predict.predecir() debe devolver "
                "3 o 4 valores"
            )

    else:

        raise ValueError(
            "El resultado de predict.predecir() "
            "no tiene un formato válido"
        )

    logger.info(
        f"🎯 EMOCIÓN: {emocion}"
    )

    logger.info(
        f"📊 CONFIANZA: {confianza:.2f}%"
    )

    logger.info(
        f"📊 TODAS: {todas}"
    )

    return (
        emocion,
        confianza,
        todas,
        consejo
    )

# ==========================================================
# SESIONES DE ANALISIS EMOCIONAL Y ESTADISTICAS
# ==========================================================

from datetime import datetime
from collections import Counter


def obtener_estadisticas_sesion(sesion_id, usuario_id):
    """Calcula las estadisticas de una sesion sin modificar el historial."""

    conn = get_db_connection()

    try:
        sesion = conn.execute(
            """
            SELECT id, fecha_inicio, fecha_fin, estado
            FROM sesiones
            WHERE id = ? AND usuario_id = ?
            """,
            (sesion_id, usuario_id)
        ).fetchone()

        if not sesion:
            return None

        registros = conn.execute(
            """
            SELECT emocion, confianza, fecha, fecha_registro
            FROM emociones
            WHERE sesion_id = ? AND usuario_id = ?
            ORDER BY id ASC
            """,
            (sesion_id, usuario_id)
        ).fetchall()

        inicio_texto = sesion["fecha_inicio"]
        fin_texto = sesion["fecha_fin"]

        def convertir_fecha(valor):
            if not valor:
                return None
            try:
                return datetime.fromisoformat(str(valor))
            except (ValueError, TypeError):
                return None

        inicio = convertir_fecha(inicio_texto)
        fin = convertir_fecha(fin_texto)

        if fin is None:
            fin = datetime.now()

        duracion = 0
        if inicio:
            duracion = max(0, int((fin - inicio).total_seconds()))

        conteo = Counter()
        minutos = {}

        for registro in registros:
            emocion = registro["emocion"] or "Sin deteccion"
            conteo[emocion] += 1

            fecha_registro = (
                registro["fecha_registro"] or registro["fecha"]
            )
            fecha = convertir_fecha(fecha_registro)

            if fecha and inicio:
                minuto = max(
                    1,
                    int((fecha - inicio).total_seconds() // 60) + 1
                )
            else:
                minuto = 1

            if minuto not in minutos:
                minutos[minuto] = Counter()

            minutos[minuto][emocion] += 1

        total = len(registros)
        emociones = []

        for emocion, cantidad in conteo.most_common():
            emociones.append({
                "emocion": emocion,
                "cantidad": cantidad,
                "porcentaje": round(
                    cantidad * 100 / total, 2
                ) if total else 0
            })

        confianza_valida = [
            float(r["confianza"])
            for r in registros
            if r["confianza"] is not None
        ]

        por_minuto = [
            {
                "minuto": minuto,
                "total": sum(datos.values()),
                "emociones": dict(datos)
            }
            for minuto, datos in sorted(minutos.items())
        ]

        cantidad_minutos = max(1, (duracion + 59) // 60)

        return {
            "success": True,
            "sesion_id": sesion_id,
            "total_detecciones": total,
            "emocion_principal": (
                conteo.most_common(1)[0][0] if conteo else "Sin detecciones"
            ),
            "duracion_segundos": duracion,
            "emociones": emociones,
            "por_minuto": por_minuto,
            "promedio_detecciones_minuto": round(
                total / cantidad_minutos, 2
            ),
            "confianza_promedio": round(
                sum(confianza_valida) / len(confianza_valida), 2
            ) if confianza_valida else 0
        }

    finally:
        conn.close()


@app.route("/sesion/iniciar", methods=["POST"])
def iniciar_sesion():
    usuario_id = session.get("usuario_id")

    if not usuario_id:
        return jsonify({
            "success": False,
            "error": "Debes iniciar sesion para registrar el analisis."
        }), 401

    conn = get_db_connection()

    try:
        usuario = (
            session.get("usuario_nombre")
            or session.get("usuario")
            or session.get("user")
            or ""
        )

        cursor = conn.execute(
            """
            INSERT INTO sesiones (usuario_id, usuario, estado)
            VALUES (?, ?, 'activa')
            """,
            (usuario_id, usuario)
        )

        conn.commit()

        return jsonify({
            "success": True,
            "sesion_id": cursor.lastrowid,
            "mensaje": "Sesion iniciada correctamente"
        }), 200

    except Exception:
        app.logger.exception("Error al iniciar sesion emocional")
        return jsonify({
            "success": False,
            "error": "No se pudo iniciar la sesion."
        }), 500

    finally:
        conn.close()


@app.route("/sesion/estadisticas", methods=["GET"])
def estadisticas_sesion():
    usuario_id = session.get("usuario_id")

    if not usuario_id:
        return jsonify({
            "success": False,
            "error": "Debes iniciar sesion."
        }), 401

    try:
        sesion_id = request.args.get("sesion_id", type=int)

        if not sesion_id:
            return jsonify({
                "success": False,
                "error": "Falta el identificador de la sesion."
            }), 400

        resultado = obtener_estadisticas_sesion(
            sesion_id, usuario_id
        )

        if resultado is None:
            return jsonify({
                "success": False,
                "error": "No se encontro la sesion."
            }), 404

        return jsonify(resultado), 200

    except Exception:
        app.logger.exception("Error al consultar estadisticas")
        return jsonify({
            "success": False,
            "error": "No se pudieron calcular las estadisticas."
        }), 500


@app.route("/sesion/finalizar", methods=["POST"])
def finalizar_sesion():
    usuario_id = session.get("usuario_id")
    datos = request.get_json(silent=True) or {}

    if not usuario_id:
        return jsonify({
            "success": False,
            "error": "Debes iniciar sesion."
        }), 401

    sesion_id = datos.get("sesion_id")

    if not sesion_id:
        return jsonify({
            "success": False,
            "error": "Falta el identificador de la sesion."
        }), 400

    conn = get_db_connection()

    try:
        cursor = conn.execute(
            """
            UPDATE sesiones
            SET fecha_fin = CURRENT_TIMESTAMP,
                estado = 'finalizada'
            WHERE id = ? AND usuario_id = ?
            """,
            (sesion_id, usuario_id)
        )

        conn.commit()

        if cursor.rowcount == 0:
            return jsonify({
                "success": False,
                "error": "No se encontro la sesion."
            }), 404

    except Exception:
        app.logger.exception("Error al finalizar sesion")
        return jsonify({
            "success": False,
            "error": "No se pudo finalizar la sesion."
        }), 500

    finally:
        conn.close()

    resultado = obtener_estadisticas_sesion(
        int(sesion_id), usuario_id
    )

    if resultado is None:
        return jsonify({
            "success": False,
            "error": "No se encontraron las estadisticas."
        }), 404

    resultado["mensaje"] = "Sesion finalizada correctamente"
    return jsonify(resultado), 200

# ==========================================================
# ANALIZAR EMOCIÓN
# ==========================================================

@app.route(
    "/analizar",
    methods=["POST"]
)
def analizar():

    try:

        logger.info("=" * 60)

        logger.info(
            "📥 /analizar"
        )

        logger.info(
            "🧠 INICIANDO ANÁLISIS"
        )

        # ==================================================
        # COMPROBAR SESIÓN
        # ==================================================

        usuario_id = session.get(
            "usuario_id"
        )

        usuario = session.get(
            "user"
        )

        if not usuario_id and not usuario:

            logger.warning(
                "⚠️ Análisis rechazado: usuario no autenticado"
            )

            return jsonify({

                "success": False,

                "error":
                    "Debes iniciar sesión para analizar emociones."

            }), 401

        # ==================================================
        # OBTENER JSON
        # ==================================================

        data = request.get_json(
            silent=True
        )

        if not data:

            return jsonify({

                "success": False,

                "error":
                    "JSON vacío"

            }), 400

        # ==================================================
        # OBTENER IMAGEN
        # ==================================================

        imagen_base64 = (
            data.get("image")
            or data.get("imagen")
        )

        if not imagen_base64:

            return jsonify({

                "success": False,

                "error":
                    "No se recibió imagen"

            }), 400

        # ==================================================
        # DECODIFICAR IMAGEN
        # ==================================================

        try:

            if "," in imagen_base64:

                imagen_base64 = (
                    imagen_base64.split(
                        ",",
                        1
                    )[1]
                )

            img_bytes = base64.b64decode(
                imagen_base64,
                validate=True
            )

            nparr = np.frombuffer(
                img_bytes,
                dtype=np.uint8
            )

            frame = cv2.imdecode(
                nparr,
                cv2.IMREAD_COLOR
            )

        except Exception as e:

            logger.error(
                f"❌ Error decodificando imagen: {e}"
            )

            return jsonify({

                "success": False,

                "error":
                    "Imagen inválida"

            }), 400

        if frame is None:

            return jsonify({

                "success": False,

                "error":
                    "No se pudo decodificar la imagen"

            }), 400

        # ==================================================
        # ANALIZAR
        # ==================================================

        (
            emocion,
            confianza,
            todas,
            consejo
        ) = analizar_imagen(
            frame
        )

        # ==================================================
        # SIN ROSTRO
        # ==================================================

        if emocion is None:

            return jsonify({

                "success": False,

                "error":
                    "No se detectó ningún rostro",

                "emocion":
                    "No detectado",

                "confianza":
                    0,

                "todas":
                    {},

                "consejo":
                    consejo

            })

        # ==================================================
        # OBTENER MENSAJE
        # ==================================================

        try:

            mensaje = obtener_mensaje(
                emocion
            )

        except Exception:

            mensaje = CONSEJOS.get(
                emocion,
                "Cuida de ti mismo."
            )

        # ==================================================
        # CONVERTIR RESULTADOS A JSON
        # ==================================================

        try:

            todas_json = json.dumps(
                todas,
                ensure_ascii=False
            )

        except Exception:

            todas_json = str(
                todas
            )

        # ==================================================
        # GUARDAR ANÁLISIS
        # ==================================================

        try:

            conn = get_db_connection()

            try:
                fecha_actual = fecha_hora_colombia()

                conn.execute(
                    """
                    INSERT INTO emociones
                    (
                        usuario_id,
                        usuario,
                        emocion,
                        confianza,
                        todas_emociones,
                        mensaje,
                        sesion_id,
                        fecha,
                        fecha_registro
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        usuario_id,
                        usuario,
                        emocion,
                        float(confianza),
                        todas_json,
                        mensaje,
                        data.get("sesion_id"),
                        fecha_actual,
                        fecha_actual
                    )
                )

                conn.commit()

                logger.info(
                    "Análisis guardado con fecha y hora de Colombia: %s",
                    fecha_actual
                )

            finally:
                conn.close()

        except Exception as e:

            logger.exception(
                f"Error guardando análisis: {e}"
            )

        # ==================================================
        # LIBERAR MEMORIA
        # ==================================================

        gc.collect()

        logger.info(
            "✅ ANÁLISIS COMPLETADO"
        )

        logger.info("=" * 60)

        # ==================================================
        # RESPUESTA
        # ==================================================

        return jsonify({

            "success":
                True,

            "emocion":
                emocion,

            "emotion":
                emocion,

            "confianza":
                confianza,

            "confidence":
                confianza,

            "todas":
                todas,

            "advice":
                consejo,

            "consejo":
                consejo,

            "message":
                mensaje,

            "mensaje":
                mensaje

        })

    except Exception as e:

        logger.exception(
            "❌ ERROR GENERAL EN /analizar"
        )

        gc.collect()

        return jsonify({

            "success":
                False,

            "error":
                str(e)

        }), 500


# ==========================================================
# SESIONES DE ANALISIS ESTADISTICO DE EMOTISCAN
# ==========================================================

def obtener_usuario_sesion():
    """Obtiene el identificador y nombre del usuario autenticado."""
    usuario_id = session.get("usuario_id")
    usuario = session.get("user")

    if not usuario_id and not usuario:
        return None, None

    conn = get_db_connection()
    try:
        if not usuario_id and usuario:
            fila = conn.execute(
                "SELECT id FROM usuarios WHERE usuario = ?",
                (usuario,)
            ).fetchone()

            if fila:
                usuario_id = fila["id"]

        return usuario_id, usuario
    finally:
        conn.close()


def calcular_estadisticas_sesion(conn, sesion):
    """Calcula estadísticas únicamente con las detecciones de la sesión."""
    sesion_id = sesion["id"]

    filas = conn.execute("""
        SELECT
            emocion,
            confianza,
            COALESCE(fecha_registro, fecha) AS momento
        FROM emociones
        WHERE sesion_id = ?
        ORDER BY COALESCE(fecha_registro, fecha), id
    """, (sesion_id,)).fetchall()

    meses = [
        "enero", "febrero", "marzo", "abril",
        "mayo", "junio", "julio", "agosto",
        "septiembre", "octubre", "noviembre", "diciembre"
    ]

    dias = [
        "lunes", "martes", "miércoles", "jueves",
        "viernes", "sábado", "domingo"
    ]

    detecciones = []

    for fila in filas:

        momento = fila["momento"]

        fecha_legible = "Fecha no disponible"
        hora_legible = "Hora no disponible"

        if momento:
            try:
                fecha_obj = datetime.fromisoformat(str(momento))

                fecha_legible = (
                    f"{dias[fecha_obj.weekday()]}, "
                    f"{fecha_obj.day} de "
                    f"{meses[fecha_obj.month - 1]} de "
                    f"{fecha_obj.year}"
                )

                hora_legible = fecha_obj.strftime("%I:%M %p").lower()

                hora_legible = (
                    hora_legible
                    .replace("am", "a. m.")
                    .replace("pm", "p. m.")
                    .lstrip("0")
                )

            except (ValueError, TypeError):
                pass

        detecciones.append({
            "emocion": fila["emocion"] or "Sin clasificar",
            "confianza": float(fila["confianza"] or 0),
            "fecha": fecha_legible,
            "hora": hora_legible
        })

    total = len(filas)
    conteos = {}
    por_minuto = {}
    suma_confianza = 0.0

    for fila in filas:
        emocion = fila["emocion"] or "Sin clasificar"
        conteos[emocion] = conteos.get(emocion, 0) + 1

        confianza = float(fila["confianza"] or 0)
        suma_confianza += confianza

        momento = str(fila["momento"] or "")
        minuto = momento[:16] if len(momento) >= 16 else "Sin fecha"

        if minuto not in por_minuto:
            por_minuto[minuto] = {}

        por_minuto[minuto][emocion] = (
            por_minuto[minuto].get(emocion, 0) + 1
        )

    emociones = [
        {
            "emocion": emocion,
            "cantidad": cantidad,
            "porcentaje": (cantidad / total * 100) if total else 0
        }
        for emocion, cantidad in sorted(
            conteos.items(),
            key=lambda elemento: elemento[1],
            reverse=True
        )
    ]

    minutos = [
        {
            "minuto": minuto,
            "total": sum(emociones_minuto.values()),
            "emociones": emociones_minuto
        }
        for minuto, emociones_minuto in sorted(por_minuto.items())
    ]

    inicio = sesion["fecha_inicio"]
    fin = sesion["fecha_fin"]

    def convertir_fecha(valor):
        if not valor:
            return None
        try:
            return datetime.fromisoformat(str(valor))
        except (TypeError, ValueError):
            return None

    fecha_inicio = convertir_fecha(inicio)
    fecha_fin = convertir_fecha(fin)

    if fecha_fin is None:
        fecha_fin = datetime.now()

    duracion = 0
    if fecha_inicio:
        duracion = max(
            0,
            int((fecha_fin - fecha_inicio).total_seconds())
        )

    return {
        "success": True,
        "sesion_id": sesion_id,
        "total_detecciones": total,
        "emocion_principal": emociones[0]["emocion"] if emociones else None,
        "duracion_segundos": duracion,
        "emociones": emociones,
        "por_minuto": minutos,
        "promedio_detecciones_minuto": (
            total / (duracion / 60)
            if duracion > 0 else 0
        ),
        "confianza_promedio": suma_confianza / total if total else 0
    }


def buscar_sesion_propia(conn, sesion_id, usuario_id, usuario):
    """Evita consultar sesiones pertenecientes a otro usuario."""
    if usuario_id:
        return conn.execute("""
            SELECT *
            FROM sesiones
            WHERE id = ? AND usuario_id = ?
        """, (sesion_id, usuario_id)).fetchone()

    if usuario:
        return conn.execute("""
            SELECT *
            FROM sesiones
            WHERE id = ? AND usuario = ?
        """, (sesion_id, usuario)).fetchone()

    return None


@app.route("/sesion/iniciar", methods=["POST"])
def iniciar_sesion_estadistica():
    usuario_id, usuario = obtener_usuario_sesion()

    if not usuario_id and not usuario:
        return jsonify({
            "success": False,
            "error": "Debes iniciar sesión para registrar un análisis."
        }), 401

    conn = get_db_connection()

    try:
        conn.commit()

        return jsonify({
            "success": True,
            "sesion_id": cursor.lastrowid
        }), 201

    except Exception:
        conn.rollback()
        logger.exception("Error al iniciar sesión estadística")
        return jsonify({
            "success": False,
            "error": "No se pudo iniciar la sesión estadística."
        }), 500

    finally:
        conn.close()


@app.route("/sesion/estadisticas", methods=["GET"])
def estadisticas_sesion_nueva():
    usuario_id, usuario = obtener_usuario_sesion()

    if not usuario_id and not usuario:
        return jsonify({
            "success": False,
            "error": "Debes iniciar sesión."
        }), 401

    try:
        sesion_id = request.args.get("sesion_id", type=int)

        if not sesion_id:
            return jsonify({
                "success": False,
                "error": "Falta el identificador de la sesión."
            }), 400

        conn = get_db_connection()

        try:
            sesion = buscar_sesion_propia(
                conn, sesion_id, usuario_id, usuario
            )

            if not sesion:
                return jsonify({
                    "success": False,
                    "error": "No se encontró la sesión solicitada."
                }), 404

            return jsonify(
                calcular_estadisticas_sesion(conn, sesion)
            )
        finally:
            conn.close()

    except Exception:
        logger.exception("Error al calcular estadísticas")
        return jsonify({
            "success": False,
            "error": "No se pudieron calcular las estadísticas."
        }), 500


@app.route("/sesion/finalizar", methods=["POST"])
def finalizar_sesion_estadistica():
    usuario_id, usuario = obtener_usuario_sesion()

    if not usuario_id and not usuario:
        return jsonify({
            "success": False,
            "error": "Debes iniciar sesión."
        }), 401

    datos = request.get_json(silent=True) or {}
    sesion_id = datos.get("sesion_id")

    try:
        sesion_id = int(sesion_id)
    except (TypeError, ValueError):
        return jsonify({
            "success": False,
            "error": "El identificador de sesión no es válido."
        }), 400

    conn = get_db_connection()

    try:
        sesion = buscar_sesion_propia(
            conn, sesion_id, usuario_id, usuario
        )

        if not sesion:
            return jsonify({
                "success": False,
                "error": "No se encontró la sesión solicitada."
            }), 404

        if sesion["estado"] == "activa":
            conn.execute("""
                UPDATE sesiones
                SET fecha_fin = CURRENT_TIMESTAMP,
                    estado = 'finalizada'
                WHERE id = ?
            """, (sesion_id,))
            conn.commit()

        sesion = conn.execute("""
            SELECT * FROM sesiones WHERE id = ?
        """, (sesion_id,)).fetchone()

        return jsonify(
            calcular_estadisticas_sesion(conn, sesion)
        )

    except Exception:
        conn.rollback()
        logger.exception("Error al finalizar sesión estadística")
        return jsonify({
            "success": False,
            "error": "No se pudo finalizar la sesión."
        }), 500

    finally:
        conn.close()


# ==========================================================
# HISTORIAL
# ==========================================================

@app.route("/historial")
def historial():

    if not usuario_autenticado():
        return redirect("/login")

    conn = None

    try:
        conn = get_db_connection()

        usuario_id = session.get("usuario_id")
        usuario = session.get("user")

        if usuario_id:
            registros_bd = conn.execute("""
                SELECT
                    id,
                    emocion,
                    confianza,
                    todas_emociones,
                    mensaje,
                    COALESCE(fecha_registro, fecha) AS momento
                FROM emociones
                WHERE usuario_id = ?
                   OR usuario = ?
                ORDER BY momento DESC, id DESC
            """, (usuario_id, usuario)).fetchall()

        else:
            registros_bd = conn.execute("""
                SELECT
                    id,
                    emocion,
                    confianza,
                    todas_emociones,
                    mensaje,
                    COALESCE(fecha_registro, fecha) AS momento
                FROM emociones
                WHERE usuario = ?
                ORDER BY momento DESC, id DESC
            """, (usuario,)).fetchall()

        meses = [
            "enero", "febrero", "marzo", "abril",
            "mayo", "junio", "julio", "agosto",
            "septiembre", "octubre", "noviembre", "diciembre"
        ]

        dias = [
            "lunes", "martes", "miércoles", "jueves",
            "viernes", "sábado", "domingo"
        ]

        registros = []

        for fila in registros_bd:

            momento = fila["momento"]

            fecha_legible = "Fecha no disponible"
            hora_legible = "Hora no disponible"

            if momento:
                try:
                    fecha_obj = datetime.fromisoformat(str(momento))

                    fecha_legible = (
                        f"{dias[fecha_obj.weekday()]}, "
                        f"{fecha_obj.day} de "
                        f"{meses[fecha_obj.month - 1]} de "
                        f"{fecha_obj.year}"
                    )

                    hora_legible = fecha_obj.strftime(
                        "%I:%M %p"
                    ).lower()

                    hora_legible = (
                        hora_legible
                        .replace("am", "a. m.")
                        .replace("pm", "p. m.")
                        .lstrip("0")
                    )

                except (ValueError, TypeError):
                    pass

            registros.append({
                "id": fila["id"],
                "emocion": fila["emocion"],
                "confianza": fila["confianza"],
                "fecha": fecha_legible,
                "hora": hora_legible
            })

        nombre = session.get(
            "usuario_nombre",
            session.get("user", "Usuario")
        )

        return render_template(
            "historial.html",
            registros=registros,
            nombre=nombre
        )

    except Exception as e:

        logger.exception(
            f"Error cargando historial: {e}"
        )

        return "Error al cargar el historial", 500

    finally:
        if conn:
            conn.close()

# ==========================================================
# ESTADÍSTICAS SEMANALES Y MENSUALES DEL DASHBOARD
# ==========================================================

@app.route("/dashboard/estadisticas-periodo")
def estadisticas_periodo_dashboard():

    if not usuario_autenticado():
        return jsonify({
            "success": False,
            "error": "Debes iniciar sesión."
        }), 401

    conn = None

    try:
        zona_colombia = ZoneInfo("America/Bogota")
        ahora = datetime.now(zona_colombia)

        # Semana actual: lunes a domingo
        inicio_semana = (
            ahora - timedelta(days=ahora.weekday())
        ).replace(
            hour=0, minute=0, second=0, microsecond=0
        )

        fin_semana = inicio_semana + timedelta(days=7)

        # Mes actual
        inicio_mes = ahora.replace(
            day=1, hour=0, minute=0,
            second=0, microsecond=0
        )

        if ahora.month == 12:
            fin_mes = inicio_mes.replace(
                year=ahora.year + 1,
                month=1
            )
        else:
            fin_mes = inicio_mes.replace(
                month=ahora.month + 1
            )

        # Las fechas se comparan como texto ISO local:
        # YYYY-MM-DD HH:MM:SS
        inicio_semana_txt = inicio_semana.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        fin_semana_txt = fin_semana.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        inicio_mes_txt = inicio_mes.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        fin_mes_txt = fin_mes.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        usuario_id = session.get("usuario_id")
        usuario = (
            session.get("user")
            or session.get("usuario")
            or session.get("usuario_nombre")
        )

        if not usuario_id and not usuario:
            return jsonify({
                "success": False,
                "error": "No se pudo identificar al usuario."
            }), 401

        conn = get_db_connection()

        emociones = [
            "Enojo",
            "Felicidad",
            "Neutral",
            "Tristeza"
        ]

        def consultar_periodo(inicio, fin):

            filas = conn.execute("""
                SELECT
                    substr(
                        COALESCE(
                            NULLIF(fecha_registro, ''),
                            NULLIF(fecha, '')
                        ),
                        1,
                        10
                    ) AS dia,
                    emocion,
                    COUNT(*) AS cantidad
                FROM emociones
                WHERE
                    (usuario_id = ? OR usuario = ?)
                    AND COALESCE(
                        NULLIF(fecha_registro, ''),
                        NULLIF(fecha, '')
                    ) >= ?
                    AND COALESCE(
                        NULLIF(fecha_registro, ''),
                        NULLIF(fecha, '')
                    ) < ?
                GROUP BY dia, emocion
                ORDER BY dia
            """, (
                usuario_id,
                usuario,
                inicio,
                fin
            )).fetchall()

            resultado = {}

            for fila in filas:
                dia = fila["dia"]
                emocion = fila["emocion"]
                cantidad = fila["cantidad"]

                if dia not in resultado:
                    resultado[dia] = {
                        nombre: 0 for nombre in emociones
                    }

                if emocion in resultado[dia]:
                    resultado[dia][emocion] += cantidad

            return resultado

        datos_semana = consultar_periodo(
            inicio_semana_txt,
            fin_semana_txt
        )

        datos_mes = consultar_periodo(
            inicio_mes_txt,
            fin_mes_txt
        )

        nombres_dias = [
            "Lunes", "Martes", "Miércoles",
            "Jueves", "Viernes", "Sábado", "Domingo"
        ]

        etiquetas_semana = []
        totales_semana = []
        distribucion_semana = {
            emocion: [] for emocion in emociones
        }

        for numero_dia in range(7):
            fecha_dia = inicio_semana + timedelta(
                days=numero_dia
            )

            clave = fecha_dia.strftime("%Y-%m-%d")
            conteos = datos_semana.get(
                clave,
                {emocion: 0 for emocion in emociones}
            )

            etiquetas_semana.append(
                f"{nombres_dias[numero_dia]} "
                f"{fecha_dia.strftime('%d/%m')}"
            )

            total_dia = sum(conteos.values())
            totales_semana.append(total_dia)

            for emocion in emociones:
                distribucion_semana[emocion].append(
                    conteos[emocion]
                )

        # Días del mes actual
        etiquetas_mes = []
        totales_mes = []
        distribucion_mes = {
            emocion: [] for emocion in emociones
        }

        dia_actual = inicio_mes

        while dia_actual < fin_mes:
            clave = dia_actual.strftime("%Y-%m-%d")

            conteos = datos_mes.get(
                clave,
                {emocion: 0 for emocion in emociones}
            )

            etiquetas_mes.append(
                dia_actual.strftime("%d")
            )

            totales_mes.append(
                sum(conteos.values())
            )

            for emocion in emociones:
                distribucion_mes[emocion].append(
                    conteos[emocion]
                )

            dia_actual += timedelta(days=1)

        total_semana = sum(totales_semana)
        total_mes = sum(totales_mes)

        conteo_general_mes = {
            emocion: sum(distribucion_mes[emocion])
            for emocion in emociones
        }

        emocion_principal_mes = (
            max(
                conteo_general_mes,
                key=conteo_general_mes.get
            )
            if total_mes else "Sin detecciones"
        )

        emocion_principal_semana = "Sin detecciones"

        if total_semana:
            conteo_general_semana = {
                emocion: sum(distribucion_semana[emocion])
                for emocion in emociones
            }

            emocion_principal_semana = max(
                conteo_general_semana,
                key=conteo_general_semana.get
            )

        return jsonify({
            "success": True,
            "zona_horaria": "America/Bogota",
            "fecha_actualizacion": ahora.strftime(
                "%d/%m/%Y %I:%M:%S %p"
            ),
            "semana": {
                "periodo": (
                    f"{inicio_semana.strftime('%d/%m/%Y')} - "
                    f"{(fin_semana - timedelta(days=1)).strftime('%d/%m/%Y')}"
                ),
                "total": total_semana,
                "principal": emocion_principal_semana,
                "etiquetas": etiquetas_semana,
                "totales": totales_semana,
                "emociones": distribucion_semana
            },
            "mes": {
                "periodo": inicio_mes.strftime("%B de %Y"),
                "total": total_mes,
                "principal": emocion_principal_mes,
                "etiquetas": etiquetas_mes,
                "totales": totales_mes,
                "emociones": distribucion_mes
            }
        })

    except Exception:
        logger.exception(
            "Error al consultar estadísticas semanales y mensuales"
        )

        return jsonify({
            "success": False,
            "error": "No se pudieron cargar las estadísticas."
        }), 500

    finally:
        if conn:
            conn.close()

# ==========================================================
# DASHBOARD
# ==========================================================

@app.route("/dashboard")
def dashboard():

    if not usuario_autenticado():

        return redirect(
            "/login"
        )

    try:

        conn = get_db_connection()

        usuario_id = session.get(
            "usuario_id"
        )

        usuario = session.get(
            "user"
        )

        if usuario_id:

            datos = conn.execute(
                """
                SELECT
                    emocion,
                    COUNT(*) AS cantidad
                FROM emociones
                WHERE usuario_id = ?
                   OR usuario = ?
                GROUP BY emocion
                """,
                (
                    usuario_id,
                    usuario
                )
            ).fetchall()

        else:

            datos = conn.execute(
                """
                SELECT
                    emocion,
                    COUNT(*) AS cantidad
                FROM emociones
                WHERE usuario = ?
                GROUP BY emocion
                """,
                (usuario,)
            ).fetchall()

        conn.close()

        # ==================================================
        # EMOCIONES
        # ==================================================

        EMOCIONES = [
            "Enojo",
            "Felicidad",
            "Neutral",
            "Tristeza",
        ]

        conteo = {
            emocion: 0
            for emocion in EMOCIONES
        }

        for row in datos:

            emocion = row["emocion"]

            if emocion in conteo:

                conteo[emocion] = row["cantidad"]

        return render_template(

            "dashboard.html",

            conteo=conteo

        )

    except Exception as e:

        logger.exception(
            f"❌ Error dashboard: {e}"
        )

        return (
            "Error cargando dashboard",
            500
        )


# ==========================================================
# PÁGINA IMAGEN
# ==========================================================

@app.route(
    "/imagen",
    methods=["GET"]
)
def imagen():

    return render_template(
        "imagen.html"
    )


# ==========================================================
# PREDICCIÓN DE IMAGEN
# ==========================================================

@app.route(
    "/predict_image",
    methods=["POST"]
)
def predict_image():

    try:

        # ==================================================
        # COMPROBAR ARCHIVO
        # ==================================================

        if "imagen" not in request.files:

            return jsonify({

                "estado":
                    "error",

                "detalle":
                    "No se envió imagen"

            }), 400

        archivo = request.files[
            "imagen"
        ]

        if archivo.filename == "":

            return jsonify({

                "estado":
                    "error",

                "detalle":
                    "No se seleccionó imagen"

            }), 400

        # ==================================================
        # LEER IMAGEN
        # ==================================================

        file_bytes = np.frombuffer(
            archivo.read(),
            np.uint8
        )

        img = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if img is None:

            return jsonify({

                "estado":
                    "error",

                "detalle":
                    "Error al leer imagen"

            }), 400

        # ==================================================
        # ANALIZAR
        # ==================================================

        (
            emocion,
            confianza,
            todas,
            consejo
        ) = analizar_imagen(
            img
        )

        if emocion is None:

            return jsonify({

                "estado":
                    "error",

                "detalle":
                    "No se detectó ningún rostro",

                "emocion":
                    "No detectado"

            }), 400

        # ==================================================
        # MENSAJE
        # ==================================================

        try:

            mensaje = obtener_mensaje(
                emocion
            )

        except Exception:

            mensaje = CONSEJOS.get(
                emocion,
                "Cuida de ti mismo."
            )

        gc.collect()

        return jsonify({

            "estado":
                "success",

            "emocion":
                emocion,

            "confianza":
                confianza,

            "todas":
                todas,

            "consejo":
                consejo,

            "mensaje":
                mensaje

        })

    except Exception as e:

        logger.exception(
            f"❌ Error predict_image: {e}"
        )

        gc.collect()

        return jsonify({

            "estado":
                "error",

            "detalle":
                str(e)

        }), 500


# ==========================================================
# CERRAR SESIÓN
# ==========================================================

@app.route("/logout")
def logout():

    nombre = session.get(
        "usuario_nombre",
        session.get(
            "user",
            "Usuario"
        )
    )

    session.clear()

    logger.info(
        f"👋 Sesión cerrada: {nombre}"
    )

    return redirect(
        "/"
    )


# ==========================================================
# HEALTH CHECK
# ==========================================================

@app.route("/health")
def health():

    return jsonify({

        "status":
            "healthy",

        "version":
            "tflite"

    }), 200


# ==========================================================
# ARCHIVOS STATIC
# ==========================================================

@app.route(
    "/static/<path:filename>"
)
def static_files(filename):

    return send_from_directory(

        os.path.join(
            BASE_DIR,
            "static"
        ),

        filename

    )


# ==========================================================
# INICIALIZAR BASE DE DATOS
# ==========================================================

init_db()


# ==========================================================
# EJECUTAR LOCALMENTE
# ==========================================================



# ==========================================================
# HISTORIAL DE ANALISIS EMOCIONAL POR TIEMPO
# ==========================================================

@app.route("/historial-tiempo")
def historial_tiempo():
    if not usuario_autenticado():
        return redirect("/login")

    usuario_id, usuario = obtener_usuario_sesion()

    if not usuario_id and not usuario:
        return redirect("/login")

    conn = get_db_connection()

    try:
        if usuario_id:
            filas = conn.execute("""
                SELECT *
                FROM sesiones
                WHERE usuario_id = ?
                ORDER BY fecha_inicio DESC, id DESC
            """, (usuario_id,)).fetchall()
        else:
            filas = conn.execute("""
                SELECT *
                FROM sesiones
                WHERE usuario = ?
                ORDER BY fecha_inicio DESC, id DESC
            """, (usuario,)).fetchall()

        historial = []

        for fila in filas:
            estadisticas = calcular_estadisticas_sesion(
                conn, fila
            )

            historial.append({
                "id": fila["id"],
                "fecha_inicio": convertir_a_hora_colombia(
                    fila["fecha_inicio"]
                    ),
                    "fecha_fin": convertir_a_hora_colombia(
                    fila["fecha_fin"]
                     ),
                     "fecha_inicio_original": fila["fecha_inicio"],
                     "estado": fila["estado"],
                     "estadisticas": estadisticas
                     })

                    # VISTA DIARIA O MENSUAL
        vista = request.args.get("vista", "diario").lower()

        if vista not in ("diario", "mensual"):
            vista = "diario"

        nombres_meses = [
            "Enero", "Febrero", "Marzo", "Abril",
            "Mayo", "Junio", "Julio", "Agosto",
            "Septiembre", "Octubre", "Noviembre", "Diciembre"
        ]

        grupos = {}

        for item in historial:

            fecha_texto = str(
                item["fecha_inicio_original"] or ""
                )
            try:
                fecha = datetime.fromisoformat(fecha_texto)
            except (ValueError, TypeError):
                fecha = None

            if fecha:
                if vista == "mensual":
                    clave = fecha.strftime("%Y-%m")
                    etiqueta = (
                        f"{nombres_meses[fecha.month - 1]} "
                        f"{fecha.year}"
                    )
                else:
                    clave = fecha.strftime("%Y-%m-%d")
                    etiqueta = fecha.strftime("%d/%m/%Y")
            else:
                clave = "sin_fecha"
                etiqueta = "Sin fecha registrada"

            if clave not in grupos:
                grupos[clave] = {
                    "periodo": etiqueta,
                    "sesiones": [],
                    "total_sesiones": 0,
                    "total_detecciones": 0,
                    "duracion_segundos": 0
                }

            datos = item["estadisticas"]

            grupos[clave]["sesiones"].append(item)
            grupos[clave]["total_sesiones"] += 1
            grupos[clave]["total_detecciones"] += (
                datos["total_detecciones"]
            )
            grupos[clave]["duracion_segundos"] += (
                datos["duracion_segundos"]
            )

        grupos_historial = list(grupos.values())
        nombre = (
            session.get("usuario_nombre")
            or usuario
            or "Usuario"
        )
        return render_template(
            "historial_tiempo.html",
            historial=historial,
            grupos_historial=grupos_historial,
            vista=vista,
            nombre=nombre
        )

    except Exception:
        app.logger.exception(
            "Error al cargar el historial de an?lisis por tiempo"
        )
        return "Error al cargar el historial de an?lisis por tiempo.", 500

    finally:
        conn.close()

# ==========================================================
# LIMPIAR HISTORIAL GENERAL DE EMOCIONES
# ==========================================================

@app.route("/historial/limpiar", methods=["POST"])
def limpiar_historial():

    if not usuario_autenticado():
        return jsonify({
            "success": False,
            "error": "Debes iniciar sesión."
        }), 401

    usuario_id, usuario = obtener_usuario_sesion()

    if not usuario_id and not usuario:
        return jsonify({
            "success": False,
            "error": "No se pudo identificar al usuario."
        }), 401

    conn = get_db_connection()

    try:

        conn.execute("""
            DELETE FROM emociones
            WHERE usuario_id = ?
               OR usuario = ?
        """, (usuario_id, usuario))

        conn.execute("""
            DELETE FROM sesiones
            WHERE usuario_id = ?
               OR usuario = ?
        """, (usuario_id, usuario))

        conn.commit()

        logger.info(
            "Historial general limpiado para: %s",
            usuario
        )

        return jsonify({
            "success": True,
            "mensaje": "Tu historial se limpió correctamente."
        }), 200

    except Exception:

        conn.rollback()

        logger.exception(
            "Error al limpiar el historial general"
        )

        return jsonify({
            "success": False,
            "error": "No se pudo limpiar el historial."
        }), 500

    finally:
        conn.close()


# ==========================================================
# EXPORTAR HISTORIAL DE ANALISIS POR TIEMPO A EXCEL
# ==========================================================


@app.route("/historial-tiempo/exportar-excel")
def exportar_historial_tiempo_excel():

    if not usuario_autenticado():
        return redirect("/login")

    usuario_id, usuario = obtener_usuario_sesion()

    if not usuario_id and not usuario:
        return redirect("/login")

    conn = get_db_connection()

    try:
        if usuario_id:
            filas = conn.execute("""
                SELECT *
                FROM sesiones
                WHERE usuario_id = ?
                ORDER BY fecha_inicio DESC, id DESC
            """, (usuario_id,)).fetchall()

            parametros_usuario = (usuario_id, usuario)

        else:
            filas = conn.execute("""
                SELECT *
                FROM sesiones
                WHERE usuario = ?
                ORDER BY fecha_inicio DESC, id DESC
            """, (usuario,)).fetchall()

            parametros_usuario = (usuario_id, usuario)

        libro = Workbook()

        emociones = [
            "Enojo",
            "Felicidad",
            "Neutral",
            "Tristeza"
        ]

        # ==================================================
        # HOJA 1: RESUMEN DE SESIONES
        # ==================================================

        resumen = libro.active
        resumen.title = "Resumen de sesiones"

        resumen.append([
        "ID de sesión",
        "Fecha de inicio",
        "Fecha de finalización",
        "Estado",
        "Duración (segundos)",
        "Total de detecciones",
        "Emoción principal",
        "Confianza promedio (%)",
        "Totales por emoción"
        ])

        # ==================================================
        # HOJA 2: DETALLE POR MINUTO
        # ==================================================

        detalle = libro.create_sheet("Detalle por minuto")

        detalle.append([
            "ID de sesión",
            "Fecha de inicio",
            "Fecha de finalización",
            "Estado",
            "Duración (segundos)",
            "Total de detecciones",
            "Emoción principal",
            "Confianza promedio (%)",
            "Totales por emoción"
        ])

        for fila in filas:

            estadisticas = calcular_estadisticas_sesion(
                conn, fila
            )

            distribucion = "; ".join(
                "{}: {} ({:.2f}%)".format(
                    emocion["emocion"],
                    emocion["cantidad"],
                    emocion["porcentaje"]
                )
                for emocion in estadisticas["emociones"]
            )

            resumen.append([
                fila["id"],
                fila["fecha_inicio"],
                fila["fecha_fin"],
                fila["estado"],
                estadisticas["duracion_segundos"],
                estadisticas["total_detecciones"],
                estadisticas["emocion_principal"] or "Sin detecciones",
                round(estadisticas["confianza_promedio"], 2),
                distribucion or "Sin detecciones"
            ])

            for minuto in estadisticas["por_minuto"]:

                for emocion, cantidad in minuto["emociones"].items():

                    detalle.append([
                        fila["id"],
                        fila["fecha_inicio"],
                        minuto["minuto"],
                        minuto["total"],
                        emocion,
                        cantidad
                    ])

        # ==================================================
        # CONSULTAR EMOCIONES REALES DEL USUARIO
        # ==================================================

        zona = ZoneInfo("America/Bogota")
        ahora = datetime.now(zona)

        inicio_semana = (
            ahora - timedelta(days=ahora.weekday())
        ).replace(
            hour=0, minute=0, second=0, microsecond=0
        )

        fin_semana = inicio_semana + timedelta(days=7)

        inicio_mes = ahora.replace(
            day=1, hour=0, minute=0,
            second=0, microsecond=0
        )

        if ahora.month == 12:
            fin_mes = inicio_mes.replace(
                year=ahora.year + 1,
                month=1
            )
        else:
            fin_mes = inicio_mes.replace(
                month=ahora.month + 1
            )

        inicio_semana_txt = inicio_semana.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        fin_semana_txt = fin_semana.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        inicio_mes_txt = inicio_mes.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        fin_mes_txt = fin_mes.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        def consultar_emociones(inicio, fin):

            filas_emociones = conn.execute("""
                SELECT
                    substr(
                        COALESCE(
                            NULLIF(fecha_registro, ''),
                            NULLIF(fecha, '')
                        ),
                        1,
                        10
                    ) AS dia,
                    emocion,
                    COUNT(*) AS cantidad
                FROM emociones
                WHERE
                    (usuario_id = ? OR usuario = ?)
                    AND COALESCE(
                        NULLIF(fecha_registro, ''),
                        NULLIF(fecha, '')
                    ) >= ?
                    AND COALESCE(
                        NULLIF(fecha_registro, ''),
                        NULLIF(fecha, '')
                    ) < ?
                GROUP BY dia, emocion
            """, (
                usuario_id,
                usuario,
                inicio,
                fin
            )).fetchall()

            resultado = {}

            for fila in filas_emociones:

                dia = fila["dia"]
                emocion = fila["emocion"]

                if dia not in resultado:
                    resultado[dia] = {
                        nombre: 0 for nombre in emociones
                    }

                if emocion in resultado[dia]:
                    resultado[dia][emocion] += fila["cantidad"]

            return resultado

        datos_semana = consultar_emociones(
            inicio_semana_txt,
            fin_semana_txt
        )

        datos_mes = consultar_emociones(
            inicio_mes_txt,
            fin_mes_txt
        )

        # ==================================================
        # HOJA 3: RESUMEN SEMANAL
        # ==================================================

        semanal = libro.create_sheet("Resumen semanal")

        semanal.append([
            "Día",
            "Fecha",
            "Enojo",
            "Felicidad",
            "Neutral",
            "Tristeza",
            "Total"
        ])

        nombres_dias = [
            "Lunes", "Martes", "Miércoles",
            "Jueves", "Viernes", "Sábado", "Domingo"
        ]

        for numero in range(7):

            fecha_dia = inicio_semana + timedelta(
                days=numero
            )

            clave = fecha_dia.strftime("%Y-%m-%d")

            conteos = datos_semana.get(
                clave,
                {emocion: 0 for emocion in emociones}
            )

            total = sum(conteos.values())

            semanal.append([
                nombres_dias[numero],
                clave,
                conteos["Enojo"],
                conteos["Felicidad"],
                conteos["Neutral"],
                conteos["Tristeza"],
                total
            ])

        # ==================================================
        # HOJA 4: RESUMEN MENSUAL
        # ==================================================

        mensual = libro.create_sheet("Resumen mensual")

        mensual.append([
            "Fecha",
            "Enojo",
            "Felicidad",
            "Neutral",
            "Tristeza",
            "Total"
        ])

        dia_actual = inicio_mes

        while dia_actual < fin_mes:

            clave = dia_actual.strftime("%Y-%m-%d")

            conteos = datos_mes.get(
                clave,
                {emocion: 0 for emocion in emociones}
            )

            mensual.append([
                clave,
                conteos["Enojo"],
                conteos["Felicidad"],
                conteos["Neutral"],
                conteos["Tristeza"],
                sum(conteos.values())
            ])

            dia_actual += timedelta(days=1)

        # ==================================================
        # GRÁFICA SEMANAL
        # ==================================================

        grafica_semanal = BarChart()

        grafica_semanal.type = "col"
        grafica_semanal.style = 10
        grafica_semanal.title = "Detecciones por emoción - Semana"
        grafica_semanal.y_axis.title = "Cantidad"
        grafica_semanal.x_axis.title = "Días"
        grafica_semanal.height = 10
        grafica_semanal.width = 22
        grafica_semanal.grouping = "stacked"
        grafica_semanal.overlap = 100

        datos = Reference(
            semanal,
            min_col=3,
            max_col=6,
            min_row=1,
            max_row=8
        )

        categorias = Reference(
            semanal,
            min_col=1,
            min_row=2,
            max_row=8
        )

        grafica_semanal.add_data(
            datos,
            titles_from_data=True
        )

        grafica_semanal.set_categories(categorias)

        hoja_grafica_semana = libro.create_sheet(
            "Gráfica semanal"
        )

        hoja_grafica_semana.add_chart(
            grafica_semanal,
            "A1"
        )

        # ==================================================
        # GRÁFICA MENSUAL
        # ==================================================

        grafica_mensual = BarChart()

        grafica_mensual.type = "col"
        grafica_mensual.style = 10
        grafica_mensual.title = "Detecciones por emoción - Mes"
        grafica_mensual.y_axis.title = "Cantidad"
        grafica_mensual.x_axis.title = "Días del mes"
        grafica_mensual.height = 12
        grafica_mensual.width = 25
        grafica_mensual.grouping = "stacked"
        grafica_mensual.overlap = 100

        datos = Reference(
            mensual,
            min_col=2,
            max_col=5,
            min_row=1,
            max_row=mensual.max_row
        )

        categorias = Reference(
            mensual,
            min_col=1,
            min_row=2,
            max_row=mensual.max_row
        )

        grafica_mensual.add_data(
            datos,
            titles_from_data=True
        )

        grafica_mensual.set_categories(categorias)

        hoja_grafica_mes = libro.create_sheet(
            "Gráfica mensual"
        )

        hoja_grafica_mes.add_chart(
            grafica_mensual,
            "A1"
        )

        # ==================================================
        # FORMATO DE TODAS LAS HOJAS DE DATOS
        # ==================================================

        for hoja in libro.worksheets:

            if hoja.max_row > 0 and hoja.max_column > 0:

                hoja.freeze_panes = "A2"

                for celda in hoja[1]:

                    celda.font = Font(
                        bold=True,
                        color="FFFFFF"
                    )

                    celda.fill = PatternFill(
                        fill_type="solid",
                        fgColor="49366F"
                    )

                    celda.alignment = Alignment(
                        horizontal="center"
                    )

                if hoja.max_row > 1:

                    hoja.auto_filter.ref = hoja.dimensions

                for columna in hoja.columns:

                    letra = columna[0].column_letter

                    ancho = max(
                        len(str(celda.value or ""))
                        for celda in columna
                        if celda.data_type != "f"
                    ) if any(
                        celda.data_type != "f"
                        for celda in columna
                    ) else 14

                    hoja.column_dimensions[letra].width = min(
                        max(ancho + 3, 14),
                        45
                    )

        # ==================================================
        # GUARDAR EXCEL
        # ==================================================

        salida = io.BytesIO()

        libro.save(salida)

        salida.seek(0)

        return send_file(
            salida,
            as_attachment=True,
            download_name="historial_emotiscan.xlsx",
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    except Exception:

        app.logger.exception(
            "Error al exportar el historial por tiempo a Excel"
        )

        return "Error al generar el archivo Excel.", 500

    finally:
        conn.close()


@app.route("/crear-usuario-demo", methods=["POST"])
def crear_usuario_demo():
    import os

    clave = os.environ.get("EMOTISCAN_SETUP_KEY")
    datos = request.get_json(silent=True) or {}

    if not clave or datos.get("key") != clave:
        return jsonify({"success": False, "error": "No autorizado"}), 401

    conn = None

    try:
        conn = get_db_connection()

        cursor = conn.execute("""
            INSERT OR IGNORE INTO usuarios
            (nombre, email, password, usuario)
            VALUES (?, ?, ?, ?)
        """, (
            "Usuario de demostracion",
            None,
            generate_password_hash("EmotiScan2026!"),
            "demostracion"
        ))

        conn.commit()

        return jsonify({
            "success": True,
            "mensaje": (
                "Usuario creado"
                if cursor.rowcount == 1
                else "El usuario ya existia"
            )
        })

    except Exception:
        if conn:
            conn.rollback()

        logger.exception("Error creando usuario demo")
        return jsonify({"success": False, "error": "Error al crear usuario"}), 500

    finally:
        if conn:
            conn.close()

if __name__ == "__main__":

    # ======================================================
    # CARGAR MODELO
    # ======================================================

    try:

        predict.cargar_modelo()

        logger.info(
            "✅ Modelo cargado correctamente"
        )

    except Exception as e:

        logger.exception(
            "⚠️ No se pudo cargar el modelo al iniciar"
        )

    # ======================================================
    # PUERTO
    # ======================================================

    port = int(
        os.environ.get(
            "PORT",
            10000
        )
    )

    logger.info(
        f"🚀 Servidor iniciando en puerto {port}"
    )

    app.run(

        host="0.0.0.0",

        port=port,

        debug=False

    )