from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.options import Options
import time
from bs4 import BeautifulSoup
import os
from dotenv import load_dotenv

load_dotenv()

chrome_options = Options()
chrome_options.add_argument("--headless")  # No browser window
chrome_options.add_argument("--disable-gpu")
chrome_options.add_argument("--no-sandbox")
chrome_options.add_argument(f"user-agent={os.getenv('USER_AGENT')}")  # Spoof browser

driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=chrome_options)

url = "https://www.comsats.edu.pk/comsats-campuses.aspx"
driver.get(url)
time.sleep(3)  

soup = BeautifulSoup(driver.page_source, "html.parser")
page_text = soup.get_text(separator="\n").strip()

driver.quit()

# print("✅ Page loaded successfully.\n")
# print(page_text[:1000])  # Preview
# print("🔢 Total characters extracted:", len(page_text))

page_text = "\n".join([line for line in page_text.splitlines() if line.strip() and not line.strip().startswith("shift")])

# print(len(page_text))