
import sqlite3
import os
from graphviz import Digraph

# Buscar la base de datos
posibles_bases = [
    "emotiscan.db",
    "database.db",
    "app.db",
    "emotiscan.sqlite"
]

ruta = next(
    (x for x in posibles_bases if os.path.isfile(x)),
    None
)

if not ruta:
    print("No se encontró la base de datos.")
    raise SystemExit

# Abrir en modo de solo lectura
conexion = sqlite3.connect(
    f"file:{os.path.abspath(ruta)}?mode=ro",
    uri=True
)

cursor = conexion.cursor()

# Crear diagrama
diagrama = Digraph(
    "Modelo_EmotiScan",
    format="png"
)

diagrama.attr(
    rankdir="LR",
    label="MODELO DE BASE DE DATOS - EMOTISCAN",
    labelloc="t",
    fontsize="20",
    nodesep="0.8",
    ranksep="1.2"
)

diagrama.attr("node", shape="plain", fontname="Arial")

cursor.execute("""
    SELECT name FROM sqlite_master
    WHERE type='table'
    AND name NOT LIKE 'sqlite_%'
""")

tablas = [fila[0] for fila in cursor.fetchall()]

# Dibujar cada tabla y sus columnas
for tabla in tablas:
    cursor.execute(f'PRAGMA table_info("{tabla}")')
    columnas = cursor.fetchall()

    filas = ""

    for columna in columnas:
        nombre = columna[1]
        tipo = columna[2] or "INTEGER"
        pk = columna[5] == 1

        etiqueta = "PK" if pk else ""

        filas += f"""
        <TR>
          <TD ALIGN="LEFT">{etiqueta}</TD>
          <TD ALIGN="LEFT">{nombre}</TD>
          <TD ALIGN="LEFT">{tipo}</TD>
        </TR>
        """

    html = f"""
    <
    <TABLE BORDER="1" CELLBORDER="1"
           CELLSPACING="0" CELLPADDING="7"
           COLOR="#64748b">
      <TR>
        <TD COLSPAN="3" BGCOLOR="#2563eb">
          <FONT COLOR="white">
            <B>{tabla.upper()}</B>
          </FONT>
        </TD>
      </TR>
      <TR BGCOLOR="#dbeafe">
        <TD><B>Clave</B></TD>
        <TD><B>Campo</B></TD>
        <TD><B>Tipo</B></TD>
      </TR>
      {filas}
    </TABLE>
    >
    """

    diagrama.node(tabla, label=html)

# Dibujar relaciones reales declaradas en SQLite
for tabla in tablas:
    cursor.execute(f'PRAGMA foreign_key_list("{tabla}")')

    for fk in cursor.fetchall():
        tabla_padre = fk[2]
        columna_hija = fk[3]
        columna_padre = fk[4]

        diagrama.edge(
            tabla_padre,
            tabla,
            label=f"1:N\n{columna_padre} -> {columna_hija}",
            color="#16a34a",
            fontsize="9"
        )

conexion.close()

# Guardar imagen
diagrama.render(
    filename="diagrama_emotiscan",
    cleanup=True,
    view=True
)

print("Diagrama generado: diagrama_emotiscan.png")
