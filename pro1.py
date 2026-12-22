import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score

st.header("MECHINE LEANING_")
df = pd.read_csv(r"C:\Users\ADMIN\OneDrive\Desktop\ML CLASS PUMO\students_marks.csv")

st.sidebar.title("V MADHESH")
st.sidebar.header("Mechine Learning")
st.sidebar.write(" - Mechine learning is a way of Teaching computer, Then model learning Past Data and instand of giveing them Pattern or Step by Step instruction")
st.sidebar.header("Linear regression")
st.sidebar.write(" - linear regression is a method of predect number relation between input and an output")
st.sidebar.header("Logstic regresstion")
st.sidebar.write(" - logstic regression is a method predects a category calculating Probality 0 and 1 like(Pass or Fail)")

st.title("Data cleaning")
choose = st.selectbox("Select regresstion Node:", ["linear regression", "logstic regresstion"])
chart = st.selectbox("Select Your Chart", ["Bar Chart", "Scatter Plot", "Line Chart"])
st.write("Choosed Type", choose)

x = df[['study_hours', 'attendance_percent', 'previous_exam']]


# ---------------- LINEAR REGRESSION ----------------
if choose == "linear regression":
    y = df["final_marks"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    st.write("R2 score:", round(r2_score(y_test, y_pred), 3))

    fig, ax = plt.subplots(figsize=(12, 8))

    if chart == "Bar Chart":
        pos = np.arange(len(y_test))
        ax.bar(pos - 0.2, y_test.values, width=0.4, label="Actual")
        ax.bar(pos + 0.2, y_pred, width=0.4, label="Prediction")
        ax.set_title("Actual vs Predicted Marks")
        ax.set_xlabel("Test Students")
        ax.set_ylabel("Final Marks")

    elif chart == "Scatter Plot":
        ax.scatter(x_test["attendance_percent"], y_test, label="Actual")
        ax.scatter(x_test["attendance_percent"], y_pred, label="Prediction")
        ax.set_title("Scatter Plot")
        ax.set_xlabel("Attendance Percentage")
        ax.set_ylabel("Final Marks")

    elif chart == "Line Chart":
        ax.plot(y_test.values, label="Actual")
        ax.plot(y_pred, label="Prediction")
        ax.set_title("Actual vs Predicted Marks")

    ax.legend()
    ax.grid(True)
    st.pyplot(fig)
    plt.close(fig)


# ---------------- LOGISTIC REGRESSION ----------------
elif choose == "logstic regresstion":
    df["result"] = (df["final_marks"] >= 40).astype(int)
    y = df["result"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.1, random_state=42)

    model = LogisticRegression()
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    st.write("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 0), "%")

    fig, ax = plt.subplots(figsize=(12, 8))

    if chart == "Bar Chart":
        actual_fail = int((y_test == 0).sum())
        actual_pass = int((y_test == 1).sum())
        pred_fail = int((y_pred == 0).sum())
        pred_pass = int((y_pred == 1).sum())

        st.write("Fail count =", actual_fail, "Actual")
        st.write("Pass count =", actual_pass, "Actual")
        st.write("Fail count =", pred_fail, "Prediction")
        st.write("Pass count =", pred_pass, "Prediction")

        ax.bar([-0.2, 0.8], [actual_fail, actual_pass], width=0.4, label="Actual")
        ax.bar([0.2, 1.2], [pred_fail, pred_pass], width=0.4, label="Prediction")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Fail", "Pass"])
        ax.set_title("Pass / Fail Count")

    elif chart == "Scatter Plot":
        st.write("Actual Pass total:", int(y_test.sum()))
        st.write("Predicted Pass total:", int(y_pred.sum()))
        ax.scatter(x_test["attendance_percent"], y_test, label="Actual")
        ax.scatter(x_test["attendance_percent"], y_pred, label="Prediction")
        ax.set_title("Attendance vs Result")
        ax.set_xlabel("Attendance Percentage")
        ax.set_ylabel("Result (0 = Fail, 1 = Pass)")

    elif chart == "Line Chart":
        st.write("Actual Pass total:", int(y_test.sum()))
        st.write("Predicted Pass total:", int(y_pred.sum()))
        ax.plot(y_test.values, label="Actual")
        ax.plot(y_pred, label="Prediction")
        ax.set_title("Actual vs Predicted")

    ax.legend()
    ax.grid(True)
    st.pyplot(fig)
    plt.close(fig)