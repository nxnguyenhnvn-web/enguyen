

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Locally: `streamlit run app.py --server.baseUrlPath enguyen` → http://localhost:8501/enguyen.
Public: https://enguyen.streamlit.app (Streamlit Community Cloud, main file `app.py`, Python 3.12).
The FireAnt-style dark theme is set in `.streamlit/config.toml`.
`kronos_src/` holds the official Kronos model code (github.com/shiyu-coder/Kronos).
Model weights (`NeoQuasar/Kronos-mini|small|base`) download from Hugging Face on first use.
