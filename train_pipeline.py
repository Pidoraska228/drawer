import os
import glob
import numpy as np
import cv2
from PIL import Image as PILImage
from datasets import load_dataset

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from vector_artist import BezierStrokeTokenizer, IterativeVectorPainter

SAVE_DIR = "/content/drive/MyDrive/VectorArtist" if os.path.exists("/content/drive/MyDrive") else "."


def extract_clean_ink_map(pil_img, img_size: int = 96) -> np.ndarray | None:
    rgb = np.array(pil_img.convert("RGB"))
    rgb = cv2.resize(rgb, (img_size * 2, img_size * 2), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if hsv[..., 1].mean() < 25.0:
        ink = np.clip((220.0 - gray) / 140.0, 0.0, 1.0)
    else:
        g1 = cv2.GaussianBlur(gray, (3, 3), 0)
        g2 = cv2.GaussianBlur(gray, (9, 9), 0)
        ink = np.clip((g2.astype(np.float32) - g1.astype(np.float32) - 4.0) / 28.0, 0.0, 1.0)

    ink = cv2.resize(ink, (img_size, img_size), interpolation=cv2.INTER_AREA)
    if ink.mean() < 0.02 or ink.mean() > 0.45:
        return None
    return (ink * 255.0).astype(np.uint8)


def load_anime_rasters(limit: int = 1500):
    local_cache = os.path.join(SAVE_DIR, "anime_ink_96_cache.pt")
    if os.path.exists(local_cache):
        print(f"Загружаю локальный кэш из {local_cache}...")
        return torch.load(local_cache, weights_only=False)

    # Автопоиск готового кэша в /kaggle/input (если подключён Output прошлой версии!)
    kaggle_caches = glob.glob("/kaggle/input/**/anime_ink_96_cache.pt", recursive=True)
    if kaggle_caches:
        print(f"Найден готовый кэш в Kaggle Input: {kaggle_caches[0]}!")
        return torch.load(kaggle_caches[0], weights_only=False)

    ds = load_dataset("ComputerVisionAnimeProject/AnimeFaceColorization", split="train", streaming=True)
    imgs = []
    pbar = tqdm(total=limit, desc="Preparing Anime Ink Targets")
    for row in ds:
        img = row.get("sketch") or row.get("image")
        if img is None:
            continue
        ink_u8 = extract_clean_ink_map(img, img_size=96)
        if ink_u8 is not None:
            imgs.append(ink_u8)
            pbar.update(1)
        if len(imgs) >= limit:
            break
    pbar.close()

    tensor_data = torch.from_numpy(np.stack(imgs))
    torch.save(tensor_data, local_cache)
    return tensor_data


def save_bezier_gif(strokes: torch.Tensor, out_path: str, size: int = 320):
    p0, c1, c2, p1, w = BezierStrokeTokenizer.decode_control_points(strokes.detach().cpu())
    t = torch.linspace(0.0, 1.0, 20).view(1, 20, 1)
    omt = 1.0 - t
    pts = (
        (omt ** 3) * p0.unsqueeze(1)
        + 3.0 * (omt ** 2) * t * c1.unsqueeze(1)
        + 3.0 * omt * (t ** 2) * c2.unsqueeze(1)
        + (t ** 3) * p1.unsqueeze(1)
    )
    canvas = np.full((size, size, 3), (250, 248, 245), dtype=np.uint8)
    frames = [PILImage.fromarray(canvas.copy())]
    half = size / 2.0

    for i in range(pts.size(0)):
        poly = (pts[i].numpy() * half + half).astype(np.int32).reshape(-1, 1, 2)
        thick = max(1, int(round(w[i, 0].item() * half * 0.9)))
        cv2.polylines(canvas, [poly], False, (22, 22, 26), thickness=thick, lineType=cv2.LINE_AA)
        frames.append(PILImage.fromarray(canvas.copy()))

    frames.extend([frames[-1]] * 18)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=65, loop=0)


class AnimeInkDataset(Dataset):
    def __init__(self, data_u8: torch.Tensor, augment: bool = True):
        self.data = data_u8
        self.augment = augment

    def __len__(self) -> int:
        return self.data.size(0)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = self.data[idx].float() / 255.0
        if self.augment and torch.rand(1).item() < 0.5:
            img = torch.flip(img, dims=[1])
        return img.unsqueeze(0)


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = os.path.join(SAVE_DIR, "checkpoints")
    prev_dir = os.path.join(SAVE_DIR, "previews")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(prev_dir, exist_ok=True)

    data_u8 = load_anime_rasters(limit=1500)
    dataset = AnimeInkDataset(data_u8, augment=True)
    loader = DataLoader(dataset, batch_size=24, shuffle=True, num_workers=2, pin_memory=(device == "cuda"))

    model = IterativeVectorPainter(
        d_model=256, nhead=8, num_layers=4, num_steps=8, strokes_per_step=8, img_size=96
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    epochs = 50
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loader))
    tok = BezierStrokeTokenizer()

    ref_imgs = (data_u8[:2].float() / 255.0).unsqueeze(1).to(device)
    for idx in range(2):
        ref_png = ((1.0 - data_u8[idx].numpy().astype(np.float32) / 255.0) * 255.0).astype(np.uint8)
        cv2.imwrite(os.path.join(prev_dir, f"v7_target_{idx}.png"), ref_png)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}")

        for img in pbar:
            img = img.to(device)
            optimizer.zero_grad()
            loss, metrics = model.compute_loss(img)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += metrics["loss"]
            pbar.set_postfix(loss=f"{metrics['loss']:.3f}", dice=f"{metrics['dice']:.3f}")

        if epoch % 5 == 0 or epoch == 1:
            print(f"[Epoch {epoch}] Avg Loss: {total_loss / len(loader):.4f}")

        if epoch in (1, 10, 25, 40, 50):
            torch.save(model.state_dict(), os.path.join(ckpt_dir, f"painter_v7_ep{epoch}.pt"))
            pred_strokes = model.paint_full(ref_imgs)
            for idx in range(2):
                with open(os.path.join(prev_dir, f"v7_draw_{idx}_ep{epoch}.svg"), "w", encoding="utf-8") as f:
                    f.write(tok.strokes_to_svg(pred_strokes[idx]))
                save_bezier_gif(pred_strokes[idx], os.path.join(prev_dir, f"v7_timelapse_{idx}_ep{epoch}.gif"))


if __name__ == "__main__":
    train()