import cv2
from deepface import DeepFace

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # reduzir tamanho pra performance
    frame = cv2.resize(frame, (640, 480))

    try:
        # análise de emoção
        result = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False
        )

        emotion = result[0]['dominant_emotion']

        # tradução simples
        mapa = {
            "happy": "Feliz",
            "sad": "Triste",
            "angry": "Bravo",
            "surprise": "Surpreso",
            "neutral": "Neutro",
            "fear": "Medo",
            "disgust": "Nojo"
        }

        emocao_final = mapa.get(emotion, "Neutro")

    except:
        emocao_final = "Neutro"

    # HUD
    cv2.putText(frame, emocao_final, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2)

    cv2.imshow("Espelho de Humor - IA", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
