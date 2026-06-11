from pathlib import Path
import shutil


BASE_DIR = Path(__file__).resolve().parents[1]

raw_dir = BASE_DIR / "dataset" / "raw"
images_dir = BASE_DIR / "dataset" / "images"
masks_dir = BASE_DIR / "dataset" / "masks"

images_dir.mkdir(parents=True, exist_ok=True)
masks_dir.mkdir(parents=True, exist_ok=True)


def is_image_file(path):
    return path.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


if not raw_dir.exists():
    raise FileNotFoundError(f"Raw klasörü bulunamadı: {raw_dir}")

all_files = [p for p in raw_dir.rglob("*") if p.is_file() and is_image_file(p)]

print(f"Raw klasöründe bulunan toplam görüntü dosyası: {len(all_files)}")

for file_path in all_files:
    name = file_path.name

    if "_F" in name:
        target_path = images_dir / name
        shutil.copy2(file_path, target_path)

    elif "_B" in name:
        target_path = masks_dir / name
        shutil.copy2(file_path, target_path)


forged_count = len(list(images_dir.glob("*")))
mask_count = len(list(masks_dir.glob("*")))

print("Veri seti ayrıştırma tamamlandı.")
print(f"Forged görüntü sayısı: {forged_count}")
print(f"Maske sayısı: {mask_count}")

print("\nİlk 10 forged görüntü:")
for p in sorted(images_dir.glob("*"))[:10]:
    print(" -", p.name)

print("\nİlk 10 maske:")
for p in sorted(masks_dir.glob("*"))[:10]:
    print(" -", p.name)