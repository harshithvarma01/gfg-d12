import tensorflow as tf
from tensorflow.keras import layers, models
import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error

def super_resolution_model(input_size=(64,64,3), scale_factor=4):
    inputs = layers.Input(input_size)

    x = layers.Conv2D(64, 9, activation='relu', padding='same')(inputs)
    x = layers.Conv2D(32, 1, activation='relu', padding='same')(x)
    for i in range(4):
        x = layers.Conv2D(32, 5, activation='relu', padding='same')(x)
    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
    
    x = layers.UpSampling2D(size=(2,2), interpolation='bilinear')(x)
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)

    x = layers.UpSampling2D(size=(2,2), interpolation='bilinear')(x)
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(x)
    
    outputs = layers.Conv2D(3, 9, activation='sigmoid', padding='same')(x)
    return models.Model(inputs, outputs)

model = super_resolution_model()
model.summary()

img = cv2.imread("image.png")   
if img is None:
    print("Error: Could not load image. Please check the path.")
    exit()

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
original_img = cv2.resize(img, (256, 256))  

low_res = cv2.resize(img, (64,64)) 
low_res_normalized = low_res.astype(np.float32) / 255.0
low_res_input = np.expand_dims(low_res_normalized, axis=0) 
target = original_img.astype(np.float32) / 255.0
target_batch = np.expand_dims(target, axis=0)

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

print("Training model for a few epochs...")
history = model.fit(
    low_res_input, 
    target_batch, 
    epochs=50, 
    verbose=1,
    validation_split=0.0
)
enhanced = model.predict(low_res_input)
enhanced = np.clip(enhanced[0] * 255, 0, 255).astype(np.uint8)

bicubic_upscaled = cv2.resize(low_res, (256, 256), interpolation=cv2.INTER_CUBIC)

plt.figure(figsize=(15,10))

plt.subplot(2,3,1)
plt.imshow(low_res)
plt.title("Input (64x64)")
plt.axis("off")

plt.subplot(2,3,2)
plt.imshow(bicubic_upscaled)
plt.title("Bicubic Interpolation (256x256)")
plt.axis("off")

plt.subplot(2,3,3)
plt.imshow(enhanced)
plt.title("AI Enhanced (256x256)")
plt.axis("off")

plt.subplot(2,3,4)
plt.imshow(original_img)
plt.title("Original (256x256)")
plt.axis("off")

# Show training loss
plt.subplot(2,3,5)
plt.plot(history.history['loss'])
plt.title('Training Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.subplot(2,3,6)
diff = np.abs(enhanced.astype(np.float32) - bicubic_upscaled.astype(np.float32))
plt.imshow(diff.astype(np.uint8))
plt.title('Difference: AI - Bicubic')
plt.axis("off")
plt.tight_layout()
plt.show()

print(f"Original image shape: {original_img.shape}")
print(f"Low-res input shape: {low_res.shape}")
print(f"Enhanced output shape: {enhanced.shape}")
print(f"Bicubic output shape: {bicubic_upscaled.shape}")
