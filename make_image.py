import matplotlib.pyplot as plt
from PIL import Image

# 1. Put the exact name of one of your leaf images here
image_name = 'my_test_leaf.jpg' 

# 2. Load the original image
raw_img = Image.open(image_name)

# 3. Resize it to 224x224
resized_img = raw_img.resize((224, 224))

# 4. Plot them side-by-side
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(raw_img)
axes[0].set_title(f"Raw Image\nSize: {raw_img.size}")
axes[0].axis('off')

axes[1].imshow(resized_img)
axes[1].set_title(f"Resized Input Image\nSize: {resized_img.size}")
axes[1].axis('off')

# 5. Save the result and show it
plt.tight_layout()
plt.savefig('raw_vs_resized.png')
print("Image saved as raw_vs_resized.png!")
plt.show()