import os
import shutil
from collections import defaultdict

# Paths
base_dir = "../dataset/Pinterest Interior Design Images and Metadata/"
output_dir = "../dataset/final_styles/"
os.makedirs(output_dir, exist_ok=True)

# Track style counts
style_counts = defaultdict(int)

# Loop through each room (bedroom, bathroom, etc.)
for room in os.listdir(base_dir):
    room_path = os.path.join(base_dir, room)
    if os.path.isdir(room_path):
        for style in os.listdir(room_path):
            style_path = os.path.join(room_path, style)
            if os.path.isdir(style_path):
                dest_folder = os.path.join(output_dir, style)
                os.makedirs(dest_folder, exist_ok=True)

                for file in os.listdir(style_path):
                    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        src = os.path.join(style_path, file)
                        dst = os.path.join(dest_folder, f"{room}_{file}")
                        try:
                            shutil.copy(src, dst)
                            style_counts[style] += 1
                        except Exception as e:
                            print(f"⚠️ Error copying {file}: {e}")

print("\n✅ Reorganized images by style into:", output_dir)
print("\n📊 Image count per style:")
for style, count in style_counts.items():
    print(f" - {style}: {count} images")
