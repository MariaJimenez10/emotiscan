
import unittest
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC


class TestLogin(unittest.TestCase):

    def setUp(self):
        opciones = webdriver.ChromeOptions()
        opciones.add_argument("--start-maximized")

        self.driver = webdriver.Chrome(options=opciones)
        self.wait = WebDriverWait(self.driver, 20)

    def tearDown(self):
        self.driver.quit()

    def test_formulario_login(self):
        self.driver.get("https://emotiscan-2.onrender.com/")

        formulario = self.wait.until(
            EC.visibility_of_element_located(
                (By.ID, "login-form")
            )
        )

        self.assertTrue(formulario.is_displayed())

        for campo in ["usuario", "password"]:
            elemento = self.wait.until(
                EC.visibility_of_element_located(
                    (By.ID, campo)
                )
            )
            self.assertTrue(elemento.is_enabled())
            print(f"Campo disponible: {campo}")

        boton = self.driver.find_element(By.ID, "login-btn")

        self.assertTrue(boton.is_displayed())
        self.assertTrue(boton.is_enabled())

        carpeta = Path(__file__).parent / "evidencias"
        carpeta.mkdir(exist_ok=True)

        self.driver.save_screenshot(
            str(carpeta / "03_login.png")
        )

        print("PRUEBA APROBADA: formulario de login visible.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
