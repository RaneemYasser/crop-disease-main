import streamlit as st
from PIL import Image
import io
import base64

st.title("PlantGuard - Image Display Test")

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(
        io.BytesIO(uploaded_file.getvalue())
    ).convert("RGB")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    st.markdown(
        f"""
        <img
            src="data:image/png;base64,{encoded}"
            style="width:400px; max-width:100%; border-radius:12px;"
        />
        """,
        unsafe_allow_html=True
    )