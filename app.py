from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle
import os

app = Flask(__name__)

# Initialize the model (you'll need to train and save this)
# This is a placeholder - replace with your actual trained model
model = None
label_encoders = {}

def load_model():
    """Load the trained model if it exists"""
    global model
    if os.path.exists('model.pkl'):
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
    else:
        # Create a dummy model for demonstration
        # Replace this with your actual trained model
        model = RandomForestClassifier(n_estimators=100, random_state=42)

def preprocess_input(data):
    """Preprocess the input data for prediction"""
    # Convert string inputs to numeric values
    gender = 1 if data['gender'] == 'Male' else 0
    married = 1 if data['married'] == 'Yes' else 0
    dependents = int(data['dependents']) if data['dependents'] != '3+' else 3
    education = 1 if data['education'] == 'Graduate' else 0
    self_employed = 1 if data['self_employed'] == 'Yes' else 0
    credit_history = float(data['credit_history'])
    property_area = {'Urban': 2, 'Semiurban': 1, 'Rural': 0}[data['property_area']]
    
    # Calculate additional features
    total_income = float(data['applicant_income']) + float(data['coapplicant_income'])
    loan_amount = float(data['loan_amount'])
    loan_term = float(data['loan_term'])
    
    # Calculate EMI (Equated Monthly Installment)
    emi = loan_amount / loan_term if loan_term > 0 else 0
    
    # Calculate Balance Income
    balance_income = total_income - (emi * 1000)
    
    # Create feature array
    features = np.array([[
        gender,
        married,
        dependents,
        education,
        self_employed,
        float(data['applicant_income']),
        float(data['coapplicant_income']),
        loan_amount,
        loan_term,
        credit_history,
        property_area,
        total_income,
        emi,
        balance_income
    ]])
    
    return features

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Validate required fields
        required_fields = [
            'gender', 'married', 'dependents', 'education', 'self_employed',
            'applicant_income', 'coapplicant_income', 'loan_amount', 
            'loan_term', 'credit_history', 'property_area'
        ]
        
        for field in required_fields:
            if field not in data or data[field] == '':
                return jsonify({
                    'success': False,
                    'message': f'Missing required field: {field}'
                }), 400
        
        # Preprocess input
        features = preprocess_input(data)
        
        # Make prediction
        # If model is not loaded, use a rule-based system
        if model is None:
            # Simple rule-based prediction
            credit_history = float(data['credit_history'])
            total_income = float(data['applicant_income']) + float(data['coapplicant_income'])
            loan_amount = float(data['loan_amount'])
            
            # Rule: Good credit history + sufficient income
            if credit_history == 1 and total_income >= loan_amount * 0.3:
                prediction = 1  # Approved
                probability = 0.75
            else:
                prediction = 0  # Not approved
                probability = 0.25
        else:
            prediction = model.predict(features)[0]
            probability = model.predict_proba(features)[0][1]
        
        result = {
            'success': True,
            'prediction': 'Approved' if prediction == 1 else 'Not Approved',
            'probability': float(probability),
            'message': get_message(prediction, probability, data)
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error processing request: {str(e)}'
        }), 500

def get_message(prediction, probability, data):
    """Generate a detailed message based on prediction"""
    if prediction == 1:
        return f"Congratulations! Your loan application has a high probability ({probability:.1%}) of approval. Please proceed with the documentation."
    else:
        reasons = []
        if float(data['credit_history']) == 0:
            reasons.append("low credit history")
        
        total_income = float(data['applicant_income']) + float(data['coapplicant_income'])
        loan_amount = float(data['loan_amount'])
        
        if total_income < loan_amount * 0.3:
            reasons.append("insufficient income relative to loan amount")
        
        if reasons:
            return f"Your loan application has a low probability ({probability:.1%}) of approval. Reasons: {', '.join(reasons)}. Consider improving these factors."
        else:
            return f"Your loan application has a low probability ({probability:.1%}) of approval. Please review your application details."

if __name__ == '__main__':
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)