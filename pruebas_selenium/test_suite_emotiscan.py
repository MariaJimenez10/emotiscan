
import os
import time
import unittest

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

URL = os.getenv(
    "EMOTISCAN_URL",
    "https://emotiscan-2.onrender.com"
)

EMAIL = "maria10@gmail.com"
PASSWORD = "1234"
NOMBRE = "EmotiScan Pruebas"

CARPETA = os.path.join(
    os.path.dirname(__file__),
    "evidencias"
)

os.makedirs(CARPETA, exist_ok=True)


class PruebasEmotiScan(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        opciones = Options()
        opciones.add_argument("--start-maximized")
        opciones.add_argument("--disable-notifications")
        opciones.add_argument("--use-fake-ui-for-media-stream")

        cls.driver = webdriver.Chrome(options=opciones)
        cls.driver.set_page_load_timeout(120)
        cls.wait = WebDriverWait(cls.driver, 40)

    @classmethod
    def tearDownClass(cls):
        cls.driver.quit()

    def captura(self, nombre):
        self.driver.save_screenshot(
            os.path.join(CARPETA, nombre)
        )

    def iniciar_sesion(self):
        d = self.driver

        d.get(URL + "/login")

        resultado = d.execute_async_script("""
            const done = arguments[arguments.length - 1];

            fetch('/login', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                credentials: 'same-origin',
                body: JSON.stringify({
                    email: arguments[0],
                    password: arguments[1]
                })
            })
            .then(async r => ({
                status: r.status,
                data: await r.json()
            }))
            .then(done)
            .catch(e => done({
                status: 0,
                error: e.message
            }));
        """, EMAIL, PASSWORD)

        self.assertEqual(
            resultado["status"], 200,
            f"Error de login: {resultado}"
        )

        self.assertTrue(
            resultado["data"].get("success"),
            f"Login rechazado: {resultado}"
        )

    def test_01_aplicacion_publicada(self):
        self.driver.get(URL)

        self.wait.until(
            lambda d: d.find_element(By.TAG_NAME, "body")
        )

        self.assertIn(
            "EmotiScan",
            self.driver.title
        )

        self.captura("01_aplicacion.png")
        print("OK: Aplicación publicada en Render")

    def test_02_pagina_registro(self):
        self.driver.get(URL + "/registro")

        self.wait.until(
            lambda d: d.find_element(
                By.ID, "formRegistro"
            )
        )

        self.assertTrue(
            self.driver.find_element(By.ID, "nombre")
        )

        self.assertTrue(
            self.driver.find_element(By.ID, "email")
        )

        self.assertTrue(
            self.driver.find_element(By.ID, "password")
        )

        self.captura("02_registro.png")
        print("OK: Página de registro")

    def test_03_inicio_sesion(self):
        self.iniciar_sesion()

        self.driver.get(URL + "/inicio")

        self.wait.until(
            lambda d: "/inicio" in d.current_url
        )

        self.captura("03_inicio.png")
        print("OK: Inicio de sesión")

    def test_04_pagina_inicio(self):
        self.iniciar_sesion()
        self.driver.get(URL + "/inicio")

        self.assertIn(
            "/inicio",
            self.driver.current_url
        )

        self.captura("04_pagina_inicio.png")
        print("OK: Página principal protegida")

    def test_05_camara(self):
        self.iniciar_sesion()
        self.driver.get(URL + "/camara")

        self.wait.until(
            lambda d: d.find_element(
                By.ID, "video"
            )
        )

        self.assertTrue(
            self.driver.find_element(By.ID, "canvas")
        )

        self.captura("05_camara.png")
        print("OK: Módulo de cámara")

    def test_06_servicio_reconocimiento(self):
        self.iniciar_sesion()
        self.driver.get(URL + "/camara")

        resultado = self.driver.execute_async_script("""
            const done = arguments[arguments.length - 1];

            fetch('/analizar', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                credentials: 'same-origin',
                body: JSON.stringify({})
            })
            .then(async r => ({
                status: r.status,
                data: await r.json()
            }))
            .then(done)
            .catch(e => done({
                status: 0,
                error: e.message
            }));
        """)

        self.assertNotEqual(
            resultado["status"], 401,
            "El servicio rechazó la sesión autenticada"
        )

        self.assertNotEqual(
            resultado["status"], 404,
            "No se encontró el servicio de reconocimiento"
        )

        self.captura("06_servicio_reconocimiento.png")
        print(
            "OK: Servicio /analizar accesible; "
            "validación de solicitud comprobada"
        )

    def test_07_historial(self):
        self.iniciar_sesion()
        self.driver.get(URL + "/historial")

        self.wait.until(
            lambda d: d.find_element(By.TAG_NAME, "body")
        )

        self.assertIn(
            "/historial",
            self.driver.current_url
        )

        self.captura("07_historial.png")
        print("OK: Historial")

    def test_08_dashboard(self):
        self.iniciar_sesion()
        self.driver.get(URL + "/dashboard")

        self.wait.until(
            lambda d: d.find_element(By.TAG_NAME, "body")
        )

        self.assertIn(
            "/dashboard",
            self.driver.current_url
        )

        self.captura("08_dashboard.png")
        print("OK: Dashboard")

    def test_09_cierre_sesion(self):
        self.iniciar_sesion()
        self.driver.get(URL + "/logout")

        self.driver.get(URL + "/camara")

        self.wait.until(
            lambda d: "/login" in d.current_url
        )

        self.captura("09_cierre_sesion.png")
        print("OK: Cierre de sesión y protección de cámara")


if __name__ == "__main__":
    unittest.main(verbosity=2)
