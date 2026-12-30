import os
import numpy as np
import cv2
from datasets import load_dataset

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from vector_artist import BezierStrokeTokenizer, NeuralVectorPainter

SAVE_DIR = "/content/drive/MyDrive/VectorArtist" if os.path.exists("/content/drive/MyDrive") else "."


def extract_clean_ink_map(pil_img, img_size: int = 96) -> np.ndarray | None:
    """Превращает аниме-портрет в чистую карту чёрных линий [0..1] без обрубков."""
    rgb = np.array(pil_img.convert("RGB"))
    rgb = cv2.resize(rgb, (img_size * 2, img_size * 2), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if hsv[..., 1].mean() < 25.0:
        ink = np.clip((220.0 - gray) / 140.0, 0.0, 1.0)
    else:
        g1 = cv2.GaussianBlur(gray, (3, 3), 0)
        g2 = cv2.GaussianBlur(gray, (9, 9), 0)
        dog = np.clip((g2.astype(np.float32) - g1.astype(np.float32) - 4.0) / 28.0, 0.0, 1.0)
        ink = dog

    ink = cv2.resize(ink, (img_size, img_size), interpolation=cv2.INTER_AREA)
    if ink.mean() < 0.02 or ink.mean() > 0.45:
        return None
    return (ink * 255.0).astype(np.uint8)


def load_anime_rasters(limit: int = 1500):
    cache_path = os.path.join(SAVE_DIR, "anime_ink_96_cache.pt")
    if os.path.exists(cache_path):
        print(f"Загружаю чистые карты линий из {cache_path}...")
        return torch.load(cache_path, weights_only=False)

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

    tensor_data = torch.from_numpy(np.stack(imgs))  # (N, 96, 96) uint8
    torch.save(tensor_data, cache_path)
    return tensor_data


class AnimeInkDataset(Dataset):
    def __init__(self, data_u8: torch.Tensor, augment: bool = True):
        self.data = data_u8
        self.augment = augment

    def __len__(self) -> int:
        return self.data.size(0)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = self.data[idx].float() / 255.0  # (96, 96)
        if self.augment and torch.rand(1).item() < 0.5:
            img = torch.flip(img, dims=[1])
        return img.unsqueeze(0)  # (1, 96, 96)


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = os.path.join(SAVE_DIR, "checkpoints")
    prev_dir = os.path.join(SAVE_DIR, "previews")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(prev_dir, exist_ok=True)

    data_u8 = load_anime_rasters(limit=1500)
    dataset = AnimeInkDataset(data_u8, augment=True)
    loader = DataLoader(dataset, batch_size=24, shuffle=True, num_workers=2, pin_memory=(device == "cuda"))

    model = NeuralVectorPainter(
        d_model=256, nhead=8, num_layers=6, num_strokes=48, img_size=96
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    epochs = 60
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loader))
    tok = BezierStrokeTokenizer()

    # Сохраняем 2 эталонных референса в PNG, чтобы сравнивать с рисунком модели
    ref_imgs = (data_u8[:2].float() / 255.0).unsqueeze(1).to(device)
    for idx in range(2):
        ref_png = ((1.0 - data_u8[idx].numpy().astype(np.float32) / 255.0) * 255.0).astype(np.uint8)
        cv2.imwrite(os.path.join(prev_dir, f"v6_target_{idx}.png"), ref_png)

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
            pbar.set_postfix(loss=f"{metrics['loss']:.3f}", fine=f"{metrics['fine']:.3f}")

        if epoch % 10 == 0 or epoch == 1:
            print(f"[Epoch {epoch}] Avg Loss: {total_loss / len(loader):.4f}")

        if epoch in (1, 15, 30, 45, 60):
            torch.save(model.state_dict(), os.path.join(ckpt_dir, f"painter_v6_ep{epoch}.pt"))
            model.eval()
            with torch.no_grad():
                pred_strokes = model.predict_strokes(ref_imgs)
                for idx in range(2):
                    with open(os.path.join(prev_dir, f"v6_draw_{idx}_ep{epoch}.svg"), "w", encoding="utf-8") as f:
                        f.write(tok.strokes_to_svg(pred_strokes[idx], animate=False))
                    with open(os.path.join(prev_dir, f"v6_timelapse_{idx}_ep{epoch}.svg"), "w", encoding="utf-8") as f:
                        f.write(tok.strokes_to_svg(pred_strokes[idx], animate=True, step_sec=0.07))


if __name__ == "__main__":
    train()