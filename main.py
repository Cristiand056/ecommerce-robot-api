import json
import pickle
import random
import numpy as np
import nltk
from nltk.stem import SnowballStemmer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from tensorflow.keras.models import load_model

nltk.download('punkt')
nltk.download('punkt_tab')

stemmer = SnowballStemmer('spanish')
ignore_letters = ['?', '!', '.', ',']

# Carga de artefactos del entrenamiento
model = load_model('model/chatbot_model.h5')
words = pickle.load(open('model/words.pkl', 'rb'))
classes = pickle.load(open('model/classes.pkl', 'rb'))
intents = json.loads(open('model/intents.json', encoding='utf-8').read())

app = FastAPI()

# Ajusta el origin al dominio real de tu app en producción
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # 👈 agrega tu dominio de producción aquí
    allow_methods=["POST"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str
    intent: str
    confidence: float

def limpiar_frase(frase: str):
    tokens = nltk.word_tokenize(frase, language='spanish')
    tokens = [stemmer.stem(t.lower()) for t in tokens if t not in ignore_letters]
    return tokens

def bag_of_words(frase: str):
    tokens = limpiar_frase(frase)
    bag = [0] * len(words)
    for t in tokens:
        for i, w in enumerate(words):
            if w == t:
                bag[i] = 1
    return np.array(bag)

def predecir_intencion(frase: str, umbral: float = 0.6):
    bow = bag_of_words(frase)
    resultado = model.predict(np.array([bow]), verbose=0)[0]

    idx = int(np.argmax(resultado))
    confianza = float(resultado[idx])

    if confianza < umbral:
        return None, confianza

    return classes[idx], confianza

def obtener_respuesta(tag: str):
    for intent in intents['intents']:
        if intent['tag'] == tag:
            return random.choice(intent['responses'])
    return "No estoy seguro de haber entendido tu pregunta."

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    tag, confianza = predecir_intencion(req.message)

    if tag is None:
        return ChatResponse(
            reply="Perdona, no entendí bien tu pregunta. ¿Podrías reformularla?",
            intent="unknown",
            confidence=confianza,
        )

    respuesta = obtener_respuesta(tag)
    return ChatResponse(reply=respuesta, intent=tag, confidence=confianza)

@app.get("/health")
def health():
    return {"status": "ok"}