import unittest
from pathlib import Path
from getpass import getpass

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC


class TestAccesoEmotiScan(unittest.TestCase):

    def setUp(self):
        opciones = webdriver.ChromeOptions()
        opciones.add_argument("--start-maximized")

        self.driver = webdriver.Chrome(options=opciones)
        self.wait = WebDriverWait(self.driver, 25)

    def tearDown(self):
        self.driver.quit()

    def test_inicio_sesion_correcto(self):
        usuario = input("Escribe tu usuario de EmotiScan: ")
        password = getpass("Escribe tu contraseña: ")

        self.driver.get("https://emotiscan-2.onrender.com/")

        campo_usuario = self.wait.until(
            EC.visibility_of_element_located((By.ID, "usuario"))
        )

        campo_password = self.driver.find_element(By.ID, "password")

        campo_usuario.send_keys(usuario)
        campo_password.send_keys(password)

        self.driver.find_element(By.ID, "login-btn").click()

        self.wait.until(
            lambda d: "/inicio" in d.current_url
        )

        self.assertIn("/inicio", self.driver.current_url)

        print("PRUEBA APROBADA: inicio de sesión correcto.")

        carpeta = Path(__file__).parent / "evidencias"
        carpeta.mkdir(exist_ok=True)

        self.driver.save_screenshot(
            str(carpeta / "04_acceso_correcto.png")
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
