
import h5py
from tensorflow.keras.models import load_model

ruta =  r"C:\Users\betop\projectsvis\project_cnn\models\senas25.h5"

modelo = load_model(ruta)

print("\n===== ARQUITECTURA =====")
history = modelo.summary()



print(history)
print("\n===== SALIDA DEL MODELO =====")
print("Forma de salida:", modelo.output_shape)
print(modelo.history)
