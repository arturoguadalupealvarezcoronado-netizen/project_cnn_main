import cv2
import numpy as np
import tensorflow as tf

MODEL= "models/senas25.h5"

CLASES = [
  "_", "!" , "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "Ñ", "O", "P", "Q", "R", "S",
    "T", "U", "V", "W", "X", "Y", "Z" 
]

witdh = 128
height = 128

model = tf.keras.models.load_model(MODEL)


camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("No se pudo abrir la cámara")
    exit()

while True:

    ret, frame = camera.read()

    if not ret:
        print("No se pudo obtener imagen de la cámara")
        break

   
    frame = cv2.flip(frame, 1)



    height_frame, witdh_frame = frame.shape[:2]

    x1 = int(witdh_frame * 0.30)
    y1 = int(height_frame * 0.15)

    x2 = int(witdh_frame * 0.70)
    y2 = int(height_frame * 0.85)

    zone = frame[y1:y2, x1:x2]

    #cuadro
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

 
    image = cv2.resize(zone, (witdh, height))

    # Convertir BGR -> RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Normalizar entre 0 y 1
    image = image.astype("float32") / 255.0

    # Agregar dimensión del batch
    image = np.expand_dims(image, axis=0)


    predi = model.predict(image, verbose=0)

    indice = np.argmax(predi[0])
    accu = float(predi[0][indice])

    letter = CLASES[indice]


    text = f"{letter} - {accu * 100:.1f}%"

    cv2.putText(
        frame,
        text,
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 255, 0),
        3
    )

    cv2.imshow("Reconocimiento de letras", frame)

    # Presionar Q para salir
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()