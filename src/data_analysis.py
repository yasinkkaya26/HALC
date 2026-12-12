
import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_dataset

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

X, y = load_dataset()

fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for class_id, ax in enumerate(axes.flat):
    index = np.where(y == class_id)[0][0]

    ax.imshow(
        X[index].reshape(28, 28),
        cmap="gray"
    )

    ax.set_title(CLASS_NAMES[class_id])
    ax.axis("off")

plt.tight_layout()
plt.show()
