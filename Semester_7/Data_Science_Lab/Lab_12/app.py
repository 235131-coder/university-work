import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bike demand planner")

@st.cache_resource
def load():
    return joblib.load("model/models.joblib")

bundle = load()
cutoff = bundle["cutoff"]

st.title("Hourly bike demand planner")
st.write(f"For rental shift managers. An alert means demand may reach {cutoff} "
         "or more rentals in one hour, the assumed number of bikes available.")

# (label, column, minimum, maximum, whole number?, example)
FIELDS = [
    ("Hour of day (0-23, 24-hour clock)", "hr", 0, 23, True, "8"),
    ("Weekday (0 = Sunday to 6 = Saturday)", "weekday", 0, 6, True, "1"),
    ("Month (1-12)", "mnth", 1, 12, True, "6"),
    ("Public holiday (0 = no, 1 = yes)", "holiday", 0, 1, True, "0"),
    ("Forecast temperature (°C, 0 to 41)", "temp_c", 0, 41, False, "22"),
]

with st.form("inputs"):
    raw = {col: st.text_input(label, value=example, key=col)
           for label, col, _, _, _, example in FIELDS}
    submitted = st.form_submit_button("Predict")

# Results are drawn only on a valid submit, so old ones never stay on screen
if submitted:
    values, errors = {}, []
    for label, col, low, high, whole, _ in FIELDS:
        try:
            number = float(raw[col].strip())
            if not low <= number <= high or (whole and number != int(number)):
                raise ValueError
            values[col] = int(number) if whole else number
        except ValueError:
            kind = "a whole number" if whole else "a number"
            errors.append(f"{label}: enter {kind} from {low} to {high}.")
    if errors:
        for message in errors:
            st.error(message)
    else:
        row = pd.DataFrame([values])[bundle["features"]]
        estimate = bundle["regressor"].predict(row)[0]
        alert = int(bundle["classifier"].predict(row)[0])
        st.metric(f"Estimate ({bundle['units']})", f"{max(estimate, 0):.0f}")
        (st.warning if alert else st.success)(bundle["labels"][alert])
        st.caption(f"Estimate: Linear Regression. Alert: {bundle['classifier_name']}.")
        if (estimate >= cutoff) != bool(alert):
            st.info("The two results disagree because one model predicts a count and the "
                    "other predicts whether the cutoff is reached. Check current stock, "
                    "weather and local events before acting.")
        st.write("Limitation: trained on 2011-2012 Washington, D.C. data. It does not know "
                 "about rain, events or growth in ridership.")
