from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np

data = [
    {"xtics": "fever, malaria, oral, chills", "entity": "Coartem"},
    {"xtics": "fever, headache, oral, nausea", "entity": "Paracetamol"},
    {"xtics": "bacterial infection, diarrhea, oral, stomach upset", "entity": "Cipro"},
    {"xtics": "pain, inflammation, oral, drowsiness", "entity": "Ibuprofen"},
    {"xtics": "malaria, fever, injection, dizziness", "entity": "Artesunate"},
    {"xtics": "cough, cold, oral, drowsiness", "entity": "Benylin"},
    {"xtics": "fever, typhoid, oral, nausea", "entity": "Azithromycin"},
    {"xtics": "HIV, fatigue, oral, rash", "entity": "Efavirenz"},
    {"xtics": "pain, headache, oral, stomach irritation", "entity": "Aspirin"},
    {"xtics": "diarrhea, gastroenteritis, oral, dehydration", "entity": "ORS"},
    {"xtics": "umuriro, malaria, oral, ubushita", "entity": "Coartem"},
    {"xtics": "umuriro, ububabare bw'umutwe, oral, nausea", "entity": "Paracetamol"},
    {"xtics": "bacterial infection, impiswi, oral, stomach upset", "entity": "Cipro"},
    {"xtics": "ububabare, inflammation, oral, drowsiness", "entity": "Ibuprofen"},
    {"xtics": "umuriro, typhoid, oral, vomiting", "entity": "Azithromycin"},
    {"xtics": "HIV, ubutani, oral, rash", "entity": "Efavirenz"},
    {"xtics": "fever, cough, oral, sleepiness", "entity": "Benylin"},
    {"xtics": "diarrhea, vomiting, oral, dehydration", "entity": "ORS"},
    {"xtics": "malaria, chills, injection, fatigue", "entity": "Artesunate"},
    {"xtics": "pain, fever, oral, stomach pain", "entity": "Aspirin"},
    {"xtics": "umuriro, impiswi, oral, dehydration", "entity": "ORS"},
    {"xtics": "fever, rash, oral, dizziness", "entity": "Coartem"},
    {"xtics": "headache, migraine, oral, nausea", "entity": "Paracetamol"},
    {"xtics": "bacterial infection, fever, oral, rash", "entity": "Cipro"},
    {"xtics": "umuriro, ububabare, oral, drowsiness", "entity": "Ibuprofen"},
]

# initiate model and vectorizer


vectorizer = CountVectorizer()
model = MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=42)

# Prepare and vectorize data to be fed to the model 

chars = [item['xtics'] for item in data]
chars = vectorizer.fit_transform(chars)
precr = [itm['entity'] for itm in data]
model.fit(chars,precr)

# initiate user istance to enter characteristis and the model will predict th entity
print("Welcome to prescription predictor app")
print ('='*100)
while True:
    xtic = input("Enter the xtics (comma-separated) or 'exit' to quit: ")
    if xtic.lower() == 'exit' or xtic.lower() == 'quit' or not len(xtic.strip()):
        print("Exiting the application.")
        break
    xtic = vectorizer.transform([xtic])
    prediction = model.predict(xtic)[0]
    confidence_score = model.predict_proba(xtic)[0]
    print(model.predict_proba(xtic))
    confidence_score = np.max(confidence_score) * 100  # Convert to percentage
    print(f"Predicted entity: {prediction} with confidence score: {confidence_score:.2f}%\n")
    print("=" * 100)
    
