import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score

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


BASE_DIR = Path(__file__).resolve().parents[1]

images_dir = BASE_DIR / "dataset" / "images"
masks_dir = BASE_DIR / "dataset" / "masks"

results_dir = BASE_DIR / "results"
pred_dir = results_dir / "predicted_masks"
overlay_dir = results_dir / "overlays"

pred_dir.mkdir(parents=True, exist_ok=True)
overlay_dir.mkdir(parents=True, exist_ok=True)


def find_first_image_and_mask():
    image_files = sorted(images_dir.glob("*_F*.png"))

    if len(image_files) == 0:
        raise FileNotFoundError("dataset/images içinde *_F*.png formatında forged görüntü bulunamadı.")

    for image_path in image_files:
        mask_name = image_path.name.replace("_F", "_B")
        mask_path = masks_dir / mask_name

        if mask_path.exists():
            return image_path, mask_path

    raise FileNotFoundError("Forged görüntülere karşılık gelen maske dosyası bulunamadı.")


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

    print("Bulunan keypoint sayısı:", len(keypoints))

    if descriptors is None or len(keypoints) < 4:
        return np.zeros(gray.shape, dtype=np.uint8), 0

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

    print("Ratio test sonrası iyi eşleşme sayısı:", len(good_matches))

    if len(good_matches) < 4:
        return np.zeros(gray.shape, dtype=np.uint8), len(good_matches)

    # ---------------------------------------------------------
    # Kayma vektörlerini kümelere ayır
    # ---------------------------------------------------------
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

    # Kümeleri eşleşme sayısına göre sırala
    sorted_clusters = sorted(
        cluster_dict.items(),
        key=lambda item: len(item[1]),
        reverse=True
    )

    print("En büyük ilk 5 vektör kümesi:")
    for key, indices in sorted_clusters[:5]:
        print(f"  Küme {key}: {len(indices)} eşleşme")

    # Sadece tek küme değil, en büyük ilk 5 kümeyi deniyoruz.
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

        print(f"Küme {cluster_key} RANSAC sonrası inlier: {len(cluster_inliers)}")

        all_inlier_matches.extend(cluster_inliers)

    print("Toplam RANSAC inlier eşleşme sayısı:", len(all_inlier_matches))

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

    return clean_mask, len(all_inlier_matches)


def calculate_metrics(gt_mask, pred_mask):
    gt_binary = (gt_mask > 0).astype(np.uint8).flatten()
    pred_binary = (pred_mask > 0).astype(np.uint8).flatten()

    precision = precision_score(gt_binary, pred_binary, zero_division=0)
    recall = recall_score(gt_binary, pred_binary, zero_division=0)
    f1 = f1_score(gt_binary, pred_binary, zero_division=0)

    return precision, recall, f1


image_path, mask_path = find_first_image_and_mask()

print("Seçilen görüntü:", image_path.name)
print("Seçilen maske:", mask_path.name)

img = imread_unicode(image_path)
gt_mask = imread_unicode(mask_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError(f"Görüntü okunamadı: {image_path}")

if gt_mask is None:
    raise FileNotFoundError(f"Maske okunamadı: {mask_path}")

pred_mask, match_count = detect_copy_move(img)

precision, recall, f1 = calculate_metrics(gt_mask, pred_mask)

print("RANSAC sonrası eşleşme sayısı:", match_count)
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

overlay = img_rgb.copy()
overlay[pred_mask > 0] = [255, 0, 0]

pred_out = pred_dir / image_path.name.replace(".png", "_pred.png")
overlay_out = overlay_dir / image_path.name.replace(".png", "_overlay.png")

imwrite_unicode(pred_out, pred_mask)
imwrite_unicode(overlay_out, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

plt.figure(figsize=(14, 4))

plt.subplot(1, 4, 1)
plt.imshow(img_rgb)
plt.title("Forged Image")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(gt_mask, cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(pred_mask, cmap="gray")
plt.title("Predicted Mask")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(overlay)
plt.title("Overlay")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Tahmin maskesi kaydedildi:", pred_out)
print("Overlay kaydedildi:", overlay_out)