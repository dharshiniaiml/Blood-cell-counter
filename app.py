"""Web demo. Run: streamlit run app.py"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from bloodcells.model import Counter, draw

st.set_page_config(page_title="Blood cell counter", page_icon="🔬")
SAMPLES = sorted((Path(__file__).parent / "samples").glob("*.jpg"))
NAMES = {"RBC": "Red cells", "WBC": "White cells", "Platelets": "Platelets"}


@st.cache_resource
def get_counter():
    return Counter()


st.title("Blood cell counter")
st.write("Finds and counts the cells in a microscope photo of a stained blood smear.")
st.warning("Student project. These are counts in one photo, not a blood test result.")

upload = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])
if upload:
    raw = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
else:
    choice = st.radio("Or try a sample", SAMPLES, format_func=lambda p: f"Sample {SAMPLES.index(p) + 1}", horizontal=True)
    raw = cv2.imread(str(choice))

if raw is None:
    st.error("This file couldn't be read. Try a JPG or PNG photo.")
else:
    image = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    try:
        cells = get_counter().count(image)
    except ValueError as error:
        st.error(str(error))
    else:
        for column, (key, label) in zip(st.columns(3), NAMES.items()):
            column.metric(label, len(cells[key]))
        st.image(draw(image, cells), caption="Red dot: red cell. Blue dot: white cell. Green dot: platelet.")
        st.caption("Works only on photos like the samples. It will give wrong counts on other kinds of image.")
