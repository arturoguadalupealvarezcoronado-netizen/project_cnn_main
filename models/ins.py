import h5py
import json

archivo =  r"C:\Users\betop\projectsvis\project_cnn\models\senas25.h5"


with h5py.File(archivo, "r") as f:
    print("Contenido del H5:")
    for key in f.keys():
        print("-", key)

    print("\nAtributos:")
    for key in f.attrs.keys():
        print("-", key)

    if "training_config" in f.attrs:
        config = f.attrs["training_config"]

        if isinstance(config, bytes):
            config = config.decode("utf-8")

        print("\nTraining config:")
        print(json.loads(config))