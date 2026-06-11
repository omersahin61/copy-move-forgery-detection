import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parents[1]

images_dir = BASE_DIR / "dataset" / "images"
masks_dir = BASE_DIR / "dataset" / "masks"

results_dir = BASE_DIR / "results"
pred_dir = results_dir / "predicted_masks"
overlay_dir = results_dir / "overlays"

pred_dir.mkdir(parents=True, exist_ok=True)
overlay_dir.mkdir(parents=True, exist_ok=True)


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    return img


def imwrite_unicode(path, img):
    ext = Path(path).suffix
    success, encoded_img = cv2.imencode(ext, img)
    if success:
        encoded_img.tofile(str(path))
    return success


def detect_copy_move(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(
        nfeatures=8000,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        patchSize=31
    )

    keypoints, descriptors = orb.detectAndCompute(gray, None)

    if descriptors is None or len(keypoints) < 4:
        return np.zeros(gray.shape, dtype=np.uint8), 0, 0, 0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn_matches = bf.knnMatch(descriptors, descriptors, k=3)

    good_matches = []

    for matches in knn_matches:
        valid_matches = [m for m in matches if m.queryIdx != m.trainIdx]

        if len(valid_matches) < 2:
            continue

        m = valid_matches[0]
        n = valid_matches[1]

        pt1 = np.array(keypoints[m.queryIdx].pt)
        pt2 = np.array(keypoints[m.trainIdx].pt)

        spatial_distance = np.linalg.norm(pt1 - pt2)

        if m.distance < 0.85 * n.distance and spatial_distance > 25:
            good_matches.append(m)

    if len(good_matches) < 4:
        return np.zeros(gray.shape, dtype=np.uint8), len(keypoints), len(good_matches), 0

    displacement_vectors = []

    for m in good_matches:
        pt1 = np.array(keypoints[m.queryIdx].pt)
        pt2 = np.array(keypoints[m.trainIdx].pt)
        displacement_vectors.append(pt2 - pt1)

    displacement_vectors = np.array(displacement_vectors)

    bin_size = 15
    bins = np.round(displacement_vectors / bin_size).astype(int)

    cluster_dict = {}

    for i, b in enumerate(bins):
        key = (int(b[0]), int(b[1]))

        if key not in cluster_dict:
            cluster_dict[key] = []

        cluster_dict[key].append(i)

    sorted_clusters = sorted(
        cluster_dict.items(),
        key=lambda item: len(item[1]),
        reverse=True
    )

    top_k = 5
    selected_clusters = sorted_clusters[:top_k]

    all_inlier_matches = []

    for cluster_key, indices in selected_clusters:
        cluster_matches = [good_matches[i] for i in indices]

        if len(cluster_matches) < 4:
            continue

        src_pts = np.float32(
            [keypoints[m.queryIdx].pt for m in cluster_matches]
        ).reshape(-1, 1, 2)

        dst_pts = np.float32(
            [keypoints[m.trainIdx].pt for m in cluster_matches]
        ).reshape(-1, 1, 2)

        _, ransac_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 8.0)

        if ransac_mask is None:
            continue

        cluster_inliers = [
            cluster_matches[i]
            for i in range(len(cluster_matches))
            if ransac_mask[i][0] == 1
        ]

        all_inlier_matches.extend(cluster_inliers)

    pred_mask = np.zeros(gray.shape, dtype=np.uint8)

    radius = 10

    for m in all_inlier_matches:
        x1, y1 = keypoints[m.queryIdx].pt
        x2, y2 = keypoints[m.trainIdx].pt

        cv2.circle(pred_mask, (int(x1), int(y1)), radius, 255, -1)
        cv2.circle(pred_mask, (int(x2), int(y2)), radius, 255, -1)

    kernel = np.ones((5, 5), np.uint8)

    pred_mask = cv2.morphologyEx(pred_mask, cv2.MORPH_CLOSE, kernel)
    pred_mask = cv2.dilate(pred_mask, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        pred_mask, connectivity=8
    )

    clean_mask = np.zeros_like(pred_mask)

    min_area = 100

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= min_area:
            clean_mask[labels == i] = 255

    return clean_mask, len(keypoints), len(good_matches), len(all_inlier_matches)


def calculate_metrics(gt_mask, pred_mask):
    gt_binary = (gt_mask > 0).astype(np.uint8).flatten()
    pred_binary = (pred_mask > 0).astype(np.uint8).flatten()

    precision = precision_score(gt_binary, pred_binary, zero_division=0)
    recall = recall_score(gt_binary, pred_binary, zero_division=0)
    f1 = f1_score(gt_binary, pred_binary, zero_division=0)

    return precision, recall, f1


def find_mask_for_image(image_path):
    """
    CoMoFoD dosya adları için maske eşleştirme.

    Örnekler:
    001_F.png       -> 001_B.png
    001_F_BC1.png   -> 001_B.png
    001_F_CA2.png   -> 001_B.png
    002_F_NA3.png   -> 002_B.png
    """

    name = image_path.name
    image_id = name.split("_")[0]

    mask_name = f"{image_id}_B.png"
    mask_path = masks_dir / mask_name

    return mask_path


image_files = sorted([
    p for p in images_dir.glob("*_F*.png")
])


# İlk aşamada tüm veri seti yerine 20 görüntüyle deney yapıyoruz.
# Kod düzgün çalışırsa bu sayıyı 50 veya 100 yapacağız.
image_files = image_files[:1000]

rows = []

print(f"İşlenecek görüntü sayısı: {len(image_files)}")

 

for image_path in tqdm(image_files, desc="Görüntüler işleniyor"):
    mask_path = find_mask_for_image(image_path)

    if not mask_path.exists():
        print(f"Maske bulunamadı, atlandı: {image_path.name}")
        continue

    img = imread_unicode(image_path)
    gt_mask = imread_unicode(mask_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"Görüntü okunamadı, atlandı: {image_path.name}")
        continue

    if gt_mask is None:
        print(f"Maske okunamadı, atlandı: {mask_path.name}")
        continue

    pred_mask, keypoint_count, good_match_count, inlier_count = detect_copy_move(img)

    precision, recall, f1 = calculate_metrics(gt_mask, pred_mask)

    pred_out = pred_dir / image_path.name.replace(".png", "_pred.png")
    imwrite_unicode(pred_out, pred_mask)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    overlay = img_rgb.copy()
    overlay[pred_mask > 0] = [255, 0, 0]

    overlay_out = overlay_dir / image_path.name.replace(".png", "_overlay.png")
    imwrite_unicode(overlay_out, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    rows.append({
        "image": image_path.name,
        "mask": mask_path.name,
        "keypoints": keypoint_count,
        "good_matches": good_match_count,
        "ransac_inliers": inlier_count,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })


df = pd.DataFrame(rows)

csv_path = results_dir / "metrics_1000_all_variants.csv"
df.to_csv(csv_path, index=False, encoding="utf-8-sig")

print("\nDeney tamamlandı.")
print("Sonuç dosyası:", csv_path)

if len(df) > 0:
    print("\nİlk sonuçlar:")
    print(df.head())

    print("\nOrtalama metrikler:")
    print(df[["precision", "recall", "f1_score"]].mean())

    print("\nEn iyi 5 sonuç:")
    print(df.sort_values("f1_score", ascending=False).head(5)[
        ["image", "precision", "recall", "f1_score"]
    ])

    print("\nEn kötü 5 sonuç:")
    print(df.sort_values("f1_score", ascending=True).head(5)[
        ["image", "precision", "recall", "f1_score"]
    ])
else:
    print("Hiç görüntü işlenemedi.")