import io
import requests
import streamlit as st
from PIL import Image, ImageDraw

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="ANPR Panel", layout="wide")

st.title("ANPR Panel")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Upload image")
    up = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    api = st.text_input("API URL", value=API_URL)

    if up is not None:
        img = Image.open(up).convert("RGB")
        st.image(img, caption="Input image", use_container_width=True)

        if st.button("Run inference"):
            files = {"file": (up.name, up.getvalue(), up.type)}
            resp = requests.post(f"{api}/infer", files=files, timeout=120)
            data = resp.json()
            st.session_state["result"] = data
            st.session_state["img_bytes"] = up.getvalue()

with col2:
    st.subheader("Result")
    if "result" in st.session_state:
        data = st.session_state["result"]
        st.write("Plate text:", data.get("plate_text", ""))
        st.write("OCR conf:", float(data.get("ocr_conf", 0.0)))
        st.write("Elapsed ms:", float(data.get("elapsed_ms", 0.0)))

        bbox = data.get("bbox_xyxy", None)
        if bbox and "img_bytes" in st.session_state:
            img = Image.open(io.BytesIO(st.session_state["img_bytes"])).convert("RGB")
            draw = ImageDraw.Draw(img)
            x1, y1, x2, y2 = [int(v) for v in bbox]
            draw.rectangle([x1, y1, x2, y2], width=3)
            st.image(img, caption="Detection result", use_container_width=True)
