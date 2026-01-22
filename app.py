# Loan Prediction Gradio App

import gradio as gr
import pandas as pd
import pickle

# 1️⃣ Load the trained model
with open("loan_rf_pipeline.pkl", "rb") as f:  # replace with your model file
    model = pickle.load(f)

# 2️⃣ Prediction function
def predict_loan(Gender, Married, Dependents, Education, Self_Employed,
                 ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term,
                 Credit_History, Property_Area):
    
    # Pack inputs into a DataFrame
    input_df = pd.DataFrame([[
        Gender, Married, Dependents, Education, Self_Employed,
        ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term,
        Credit_History, Property_Area
    ]], columns=[
        'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term',
        'Credit_History', 'Property_Area'
    ])
    
    # Predict (0 = Loan Rejected, 1 = Loan Approved)
    pred = model.predict(input_df)[0]
    
    # Return friendly text
    if pred == 1:
        return "✅ Loan Approved"
    else:
        return "❌ Loan Rejected"

# 3️⃣ Gradio inputs
inputs = [
    gr.Radio(["Male", "Female"], label="Gender"),
    gr.Radio(["Yes", "No"], label="Married"),
    gr.Dropdown(["0", "1", "2", "3+"], label="Dependents"),
    gr.Radio(["Graduate", "Not Graduate"], label="Education"),
    gr.Radio(["Yes", "No"], label="Self Employed"),
    gr.Number(label="Applicant Income", value=2000),
    gr.Number(label="Coapplicant Income", value=0),
    gr.Number(label="Loan Amount (in thousands)", value=100),
    gr.Number(label="Loan Amount Term (in months)", value=360),
    gr.Radio([1.0, 0.0], label="Credit History (1 = Yes, 0 = No)"),
    gr.Radio(["Urban", "Semiurban", "Rural"], label="Property Area")
]

# 4️⃣ Create Gradio Interface
app = gr.Interface(
    fn=predict_loan,
    inputs=inputs,
    outputs="text",
    title="Loan Approval Predictor",
    description="Enter applicant details to predict whether the loan will be approved or rejected."
)

# 5️⃣ Launch the app
app.launch(share=True)
