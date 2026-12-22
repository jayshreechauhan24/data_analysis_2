
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="AI SGPA Predictor",
    page_icon="🎓",
    layout="centered"
)

model = joblib.load('sgpa_model.pkl')
metadata = joblib.load('metadata.pkl')

st.title("🎓 AI Student SGPA Predictor")

st.write(
    "Predict student academic performance "
    "using Artificial Intelligence and Machine Learning."
)

st.divider()

st.subheader("Enter Student Details")

with st.form("student_form"):

    student = {}

    for feature in metadata['features']:

        label = feature.replace('_', ' ').title()

        if feature in metadata['numeric']:

            student[feature] = st.number_input(
                label,
                value=None,
                placeholder="Enter value"
            )

        else:

            student[feature] = st.selectbox(
                label,
                metadata['categories'][feature],
                index=None
            )

    submit = st.form_submit_button(
        "Predict SGPA",
        use_container_width=True
    )

if submit:

    if any(v is None for v in student.values()):

        st.warning("Please complete all fields.")

    else:

        input_data = pd.DataFrame(
            [student],
            columns=metadata['features']
        )

        prediction = model.predict(input_data)

        sgpa = np.clip(prediction[0], 0, 10)

        st.divider()

        st.success("Prediction Successful!")

        st.metric(
            "Predicted SGPA",
            f"{sgpa:.2f} / 10"
        )

st.divider()

st.caption(
    "AI-Based Student Academic Performance "
    "Prediction System | Machine Learning Project"
)
