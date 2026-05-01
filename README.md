# 🩺 Diabetes Risk Predictor AI

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-GaussianNB-green.svg)

An interactive, AI-powered web application that predicts a patient's risk of developing diabetes based on 8 clinical biomarkers. Built with Python and Streamlit, this tool utilizes a pre-trained **Gaussian Naive Bayes** machine learning model.

## 🚀 Live Demo
Click here to view the Live App : https://varun-sahu-1221-diabetes-prediction-model-app-zcwkl0.streamlit.app/

## Linkedin Profile
Get in-touch with me : www.linkedin.com/in/varun-sahu-85835a381

## 🧠 The Machine Learning Model
This application is powered by a `GaussianNB` model trained on the classic **Pima Indians Diabetes Database**. 

## ✨ Features
* **Real-time AI Predictions:** Instant probability scoring based on user input.
* **Modern UI/UX:** A sleek, responsive, dark-mode dashboard built with custom CSS.
* **Biomarker Summary:** Live tracking of clinical inputs (Glucose, BMI, Insulin, etc.).
* **Confidence Metrics:** Displays the exact probability percentages calculated by the model.
  
The model analyzes the following 8 features to calculate risk:
1. Number of Pregnancies
2. Plasma Glucose Concentration
3. Diastolic Blood Pressure (mm Hg)
4. Triceps Skin Fold Thickness (mm)
5. 2-Hour Serum Insulin (mu U/ml)
6. Body Mass Index (BMI)
7. Diabetes Pedigree Function (Genetic risk)
8. Age (Years)


## 📂 Project Structure
```bash
Diabetes-Prediction-Model/
├── app.py                     # Main Streamlit application script
├── Diabetes_Naive_Bayes       # Pre-trained Scikit-Learn GaussianNB model
├── requirements.txt           # Python dependencies (streamlit, scikit-learn, etc.)
├── .gitignore                 # Files and folders for Git to ignore
├── diabetes.csv               # Dataset
└── README.md                  # Project documentation
