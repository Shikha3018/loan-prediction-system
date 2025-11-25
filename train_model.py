"""
Script to train the loan prediction model
Replace this with your actual training code from the Jupyter notebook
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import pickle


def load_and_preprocess_data(filepath):
    """Load and preprocess the loan dataset"""
    df = pd.read_csv(filepath)

    # Handle missing values
    df['Gender'].fillna(df['Gender'].mode()[0], inplace=True)
    df['Married'].fillna(df['Married'].mode()[0], inplace=True)
    df['Dependents'].fillna(df['Dependents'].mode()[0], inplace=True)
    df['Self_Employed'].fillna(df['Self_Employed'].mode()[0], inplace=True)
    df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)
    df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0], inplace=True)
    df['Credit_History'].fillna(df['Credit_History'].mode()[0], inplace=True)

    return df


def feature_engineering(df):
    """Create additional features"""
    df['TotalIncome'] = df['ApplicantIncome'] + df['CoapplicantIncome']
    df['EMI'] = df['LoanAmount'] / df['Loan_Amount_Term']
    df['BalanceIncome'] = df['TotalIncome'] - (df['EMI'] * 1000)
    return df


def encode_features(df):
    """Encode categorical variables"""
    label_encoders = {}

    categorical_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    # Dependents
    df['Dependents'] = df['Dependents'].replace('3+', 3)
    df['Dependents'] = df['Dependents'].astype(int)

    # Loan Status
    le_target = LabelEncoder()
    df['Loan_Status'] = le_target.fit_transform(df['Loan_Status'])
    label_encoders['Loan_Status'] = le_target

    return df, label_encoders


def train_model(X_train, y_train):
    """Train the Random Forest model"""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def main():
    print("Loading data...")

    df = load_and_preprocess_data(
        r"C:\Users\Admin\loan-prediction-system\data\train.csv"
    )

    print("Feature engineering...")
    df = feature_engineering(df)

    print("Encoding features...")
    df, label_encoders = encode_features(df)

    feature_cols = [
        'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
        'Loan_Amount_Term', 'Credit_History', 'Property_Area',
        'TotalIncome', 'EMI', 'BalanceIncome'
    ]

    X = df[feature_cols]
    y = df['Loan_Status']

    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training model...")
    model = train_model(X_train, y_train)

    print("Evaluating model...")
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    print(f"\nTraining Accuracy: {accuracy_score(y_train, train_pred):.4f}")
    print(f"Testing Accuracy: {accuracy_score(y_test, test_pred):.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, test_pred))

    print("\nFeature Importance:")
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(feature_importance)

    print("\nSaving model...")
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)

    print("\nSaving label encoders...")
    with open('label_encoders.pkl', 'wb') as f:
        pickle.dump(label_encoders, f)

    print("\nModel training complete!")


if __name__ == '__main__':
    main()
