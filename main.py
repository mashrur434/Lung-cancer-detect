from flask import Flask, render_template, request
import pandas as pd
import pickle
from sklearn.preprocessing import OneHotEncoder
import numpy as np

app = Flask(__name__)


# Load your trained model
model = pickle.load(open('GaussianModel.pkl', 'rb'))



@app.route('/')
def home():
    
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
       
       GENDER = request.form.get('GENDER')
 
        
       AGE = request.form.get('AGE')
        
       SMOKING = request.form.get('SMOKING')
       YELLOW_FINGERS = request.form.get('YELLOW_FINGERS')
       ANXIETY = request.form.get('ANXIETY')
       PEER_PRESSURE = request.form.get('PEER_PRESSURE')
       CHRONIC_DISEASE = request.form.get('CHRONIC DISEASE')
       FATIGUE = request.form.get('FATIGUE ')
       ALLERGY = request.form.get('ALLERGY ')
       WHEEZING = request.form.get('WHEEZING')
       ALCOHOL_CONSUMING = request.form.get('ALCOHOL CONSUMING')
       COUGHING = request.form.get('COUGHING')
       SHORTNESS_OF_BREATH = request.form.get('SHORTNESS OF BREATH')
       SWALLOWING_DIFFICULTY = request.form.get('SWALLOWING DIFFICULTY')
       CHEST_PAIN = request.form.get('CHEST PAIN')


       
       

       AGE=float(AGE)
       SMOKING=int(SMOKING)
       YELLOW_FINGERS=int(YELLOW_FINGERS)
       ANXIETY=int(ANXIETY)
       PEER_PRESSURE=int(PEER_PRESSURE)
       CHRONIC_DISEASE=int(CHRONIC_DISEASE)
       FATIGUE=int(FATIGUE)
       ALLERGY=int(ALLERGY)
       WHEEZING=int(WHEEZING)
       ALCOHOL_CONSUMING=int(ALCOHOL_CONSUMING)
       COUGHING=int(COUGHING)
       SHORTNESS_OF_BREATH=int(SHORTNESS_OF_BREATH)
       SWALLOWING_DIFFICULTY=int(SWALLOWING_DIFFICULTY)
       CHEST_PAIN=int( CHEST_PAIN)

      














       features = pd.DataFrame([[GENDER,
             AGE, SMOKING, YELLOW_FINGERS, ANXIETY, PEER_PRESSURE,
            CHRONIC_DISEASE, FATIGUE, ALLERGY, WHEEZING,
            ALCOHOL_CONSUMING, COUGHING, SHORTNESS_OF_BREATH,
            SWALLOWING_DIFFICULTY, CHEST_PAIN
        ]], columns=[
            'GENDER','AGE', 'SMOKING', 'YELLOW_FINGERS', 'ANXIETY', 'PEER_PRESSURE',
            'CHRONIC DISEASE', 'FATIGUE ', 'ALLERGY ', 'WHEEZING',
            'ALCOHOL CONSUMING', 'COUGHING', 'SHORTNESS OF BREATH',
            'SWALLOWING DIFFICULTY', 'CHEST PAIN'
        ])

        # Ensure everything is numeric
       

        # Make prediction
       prediction = model.predict(features)[0]

        # Convert prediction to readable result
       result = "Yes (Lung Cancer patient)" if prediction == 0 else "No (No Lung cancer detected)"

       return render_template('index.html', prediction=result)

    except Exception as e:
       raise e


if __name__ == '__main__':
    app.run(debug=True)
