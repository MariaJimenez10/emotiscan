
import os
import unittest

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

URL = "https://emotiscan-2.onrender.com"

CARPETA = os.path.join(
    os.path.dirname(__file__),
    "evidencias"
)


class PruebaApertura(unittest.TestCase):

    def test_apertura_aplicacion(self):
        opciones = Options()
        opciones.add_argument("--start-maximized")

        driver = webdriver.Chrome(options=opciones)
        driver.set_page_load_timeout(120)

        try:
            driver.get(URL)

            WebDriverWait(driver, 120).until(
                lambda d: d.find_element(By.TAG_NAME, "body")
            )

            self.assertNotIn(
                "Application loading",
                driver.title
            )

            os.makedirs(CARPETA, exist_ok=True)

            driver.save_screenshot(
                os.path.join(
                    CARPETA,
                    "01_apertura.png"
                )
            )

            print("Título:", driver.title)
            print("URL:", driver.current_url)
            print("PRUEBA APROBADA: EmotiScan abrió correctamente.")

        finally:
            driver.quit()


if __name__ == "__main__":
    unittest.main(verbosity=2)
