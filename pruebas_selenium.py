
import unittest
import os
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

URL = "https://emotiscan-2.onrender.com"

class PruebaAperturaEmotiScan(unittest.TestCase):

    def setUp(self):
        opciones = Options()
        opciones.add_argument("--start-maximized")

        self.driver = webdriver.Chrome(options=opciones)
        self.driver.set_page_load_timeout(120)

    def test_apertura_aplicacion(self):
        self.driver.get(URL)

        WebDriverWait(self.driver, 120).until(
            lambda driver: driver.find_element(By.TAG_NAME, "body")
        )

        self.assertTrue(self.driver.title.strip())

        os.makedirs("evidencias", exist_ok=True)
        self.driver.save_screenshot(
            "evidencias/01_apertura_emotiscan.png"
        )

        print("Título:", self.driver.title)
        print("URL:", self.driver.current_url)
        print("PRUEBA APROBADA: La aplicación abrió correctamente.")

    def tearDown(self):
        if hasattr(self, "driver"):
            self.driver.quit()

if __name__ == "__main__":
    unittest.main(verbosity=2)
