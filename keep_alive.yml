name: Keep Streamlit app awake

on:
  schedule:
    # every 6 hours (off the top of the hour to avoid GitHub's busy slot)
    - cron: "17 */6 * * *"
  workflow_dispatch:   # lets you run it manually from the Actions tab

jobs:
  ping:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install Playwright
        run: |
          pip install playwright
          playwright install --with-deps chromium

      - name: Open the app (wakes it if asleep)
        run: python .github/keep_alive.py
        env:
          APP_URL: https://gfusion-ebj5sa8rxdet8fkmwjd5st.streamlit.app
