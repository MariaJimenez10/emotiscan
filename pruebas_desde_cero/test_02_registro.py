
import os
import unittest

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC


URL = "https://emotiscan-2.onrender.com/registro"


class PruebaRegistro(unittest.TestCase):

    def setUp(self):
        opciones = webdriver.ChromeOptions()
        opciones.add_argument("--start-maximized")
        self.driver = webdriver.Chrome(options=opciones)
        self.wait = WebDriverWait(self.driver, 20)

    def test_pantalla_registro(self):
        self.driver.get(URL)

        formulario = self.wait.until(
            EC.presence_of_element_located((By.ID, "formRegistro"))
        )

        campos = [
            "nombre",
            "email",
            "password",
            "confirmarPassword"
        ]

        for campo in campos:
            elemento = formulario.find_element(By.ID, campo)
            self.assertTrue(elemento.is_displayed())
            print(f"Campo encontrado: {campo}")

        boton = formulario.find_element(By.ID, "btnRegistro")
        self.assertTrue(boton.is_displayed())

        os.makedirs(
            "pruebas_desde_cero/evidencias",
            exist_ok=True
        )

        self.driver.save_screenshot(
            "pruebas_desde_cero/evidencias/02_registro.png"
        )

        print("PRUEBA APROBADA: formulario de registro visible.")

    def tearDown(self):
        self.driver.quit()


if __name__ == "__main__":
    unittest.main(verbosity=2)
