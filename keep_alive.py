import os
from playwright.sync_api import sync_playwright

URL = os.environ.get("APP_URL", "https://gfusion-ebj5sa8rxdet8fkmwjd5st.streamlit.app")

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=60000)

    # If the app is asleep, Streamlit shows this button. Click it to wake the app.
    wake = page.get_by_role("button", name="Yes, get this app back up!")
    try:
        wake.wait_for(timeout=15000)
        wake.click()
        print("App was asleep - wake-up button clicked.")
        page.wait_for_timeout(60000)  # give it time to boot
    except Exception:
        print("App was already awake.")

    # Stay connected briefly so the visit counts as real traffic
    page.wait_for_timeout(20000)
    browser.close()
