import os
import math
import random
import numpy as np
import cv2
from skimage.morphology import skeletonize
from datasets import load_dataset

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from vector_artist import (
    VectorStrokeTokenizer,
    VectorArtistVAE,
    CMD_PAD,
)

# Если в Colab примонтирован Google Диск — всё сохраняется туда и не пропадёт!
SAVE_DIR = "/content/drive/MyDrive/VectorArtist" if os.path.exists("/content/drive/MyDrive") else "."


def rdp_simplify(pts: list[tuple[float, float]], eps: float = 0.022) -> list[tuple[float, float]]:
    if len(pts) < 3:
        return pts
    x1, y1 = pts[0]
    x2, y2 = pts[-1]
    dx, dy = x2 - x1, y2 - y1
    line_len = math.hypot(dx, dy)

    max_dist, idx = -1.0, 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        dist = math.hypot(px - x1, py - y1) if line_len < 1e-8 else abs(dy * px - dx * py + x2 * y1 - y2 * x1) / line_len
        if dist > max_dist:
            max_dist, idx = dist, i

    if max_dist > eps:
        return rdp_simplify(pts[: idx + 1], eps)[:-1] + rdp_simplify(pts[idx:], eps)
    return [pts[0], pts[-1]]


def trace_skeleton_branches(skel: np.ndarray, min_len: int = 7) -> list[list[tuple[float, float]]]:
    H, W = skel.shape
    deg = cv2.filter2D(skel, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - skel
    visited = np.zeros_like(skel, dtype=bool)
    neighbors = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    branches = []

    def trace_from(sy: int, sx: int):
        pts = [(float(sx), float(sy))]
        visited[sy, sx] = True
        cy, cx = sy, sx
        prev_dx, prev_dy = 0.0, 0.0

        while True:
            cands = []
            for dx, dy in neighbors:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < W and 0 <= ny < H and skel[ny, nx] > 0 and not visited[ny, nx]:
                    norm = math.hypot(dx, dy)
                    score = (dx * prev_dx + dy * prev_dy) / norm if (prev_dx or prev_dy) else 0.0
                    cands.append((score, nx, ny, dx / norm, dy / norm))
            if not cands:
                break
            cands.sort(reverse=True)
            _, nx, ny, ndx, ndy = cands[0]
            visited[ny, nx] = True
            pts.append((float(nx), float(ny)))
            prev_dx, prev_dy = ndx, ndy
            cx, cy = nx, ny

        if len(pts) >= min_len:
            branches.append(pts)

    for cond in [(skel > 0) & (deg == 1), (skel > 0) & (deg > 2), (skel > 0)]:
        ys, xs = np.where(cond)
        for y, x in zip(ys, xs):
            if not visited[y, x]:
                trace_from(y, x)
    return branches


def order_branches_spatially(branches: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    if not branches:
        return branches
    remaining = list(branches)
    ordered = [remaining.pop(0)]
    cur_x, cur_y = ordered[0][-1]

    while remaining:
        best_i, best_dist, flip = 0, float("inf"), False
        for i, br in enumerate(remaining):
            d_start = math.hypot(br[0][0] - cur_x, br[0][1] - cur_y)
            d_end = math.hypot(br[-1][0] - cur_x, br[-1][1] - cur_y)
            if d_start < best_dist:
                best_dist, best_i, flip = d_start, i, False
            if d_end < best_dist:
                best_dist, best_i, flip = d_end, i, True
        nxt = remaining.pop(best_i)
        if flip:
            nxt = nxt[::-1]
        ordered.append(nxt)
        cur_x, cur_y = nxt[-1]
    return ordered


def image_to_anime_strokes(pil_img, max_tokens: int = 230, min_tokens: int = 20) -> list[dict] | None:
    rgb = np.array(pil_img.convert("RGB"))
    rgb = cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if hsv[..., 1].mean() < 25.0:
        binary = (gray < 200).astype(np.uint8)
    else:
        g1 = cv2.GaussianBlur(gray, (3, 3), 0)
        g2 = cv2.GaussianBlur(gray, (9, 9), 0)
        dog = cv2.subtract(g2, g1)
        binary = (dog > 7).astype(np.uint8)

    if binary.sum() < 120 or binary.mean() > 0.42:
        return None

    skel = skeletonize(binary > 0).astype(np.uint8)
    branches = trace_skeleton_branches(skel, min_len=7)
    if len(branches) < 5:
        return None

    def branch_length(pts):
        return sum(math.hypot(pts[i+1][0] - pts[i][0], pts[i+1][1] - pts[i][1]) for i in range(len(pts)-1))

    branches.sort(key=branch_length, reverse=True)
    branches = branches[:75]
    max_len_px = branch_length(branches[0])
    branches = order_branches_spatially(branches)

    strokes = []
    cur_x, cur_y = 0.0, 0.0

    for br in branches:
        norm_pts = [((x - 96.0) / 96.0, (y - 96.0) / 96.0) for x, y in br]
        pts = rdp_simplify(norm_pts, eps=0.022)
        if len(pts) < 2:
            continue
        if len(strokes) + len(pts) + 1 >= max_tokens:
            break

        rel_importance = min(1.0, branch_length(br) / max(max_len_px * 0.6, 1.0))
        base_w = 0.25 + 0.45 * rel_importance

        p0x, p0y = pts[0]
        if math.hypot(p0x - cur_x, p0y - cur_y) > 1e-3:
            strokes.append({"cmd": "move", "dx": p0x - cur_x, "dy": p0y - cur_y})
            cur_x, cur_y = p0x, p0y

        n_pts = len(pts)
        for i in range(n_pts - 1):
            t_mid = (i + 0.5) / max(1, n_pts - 1)
            w = base_w * (0.7 + 0.4 * math.sin(math.pi * t_mid))
            p1x, p1y = pts[i]
            p2x, p2y = pts[i + 1]
            dx, dy = p2x - cur_x, p2y - cur_y

            if n_pts == 2:
                strokes.append({"cmd": "line", "dx": dx, "dy": dy, "w": w})
            else:
                pm1x, pm1y = pts[max(0, i - 1)]
                pp2x, pp2y = pts[min(n_pts - 1, i + 2)]
                c1x = (p2x - pm1x) / 6.0
                c1y = (p2y - pm1y) / 6.0
                c2x = dx - (pp2x - p1x) / 6.0
                c2y = dy - (pp2y - p1y) / 6.0
                strokes.append({
                    "cmd": "bezier", "dx": dx, "dy": dy,
                    "c1x": c1x, "c1y": c1y, "c2x": c2x, "c2y": c2y, "w": w,
                })
            cur_x, cur_y = p2x, p2y

    if len(strokes) < min_tokens:
        return None
    return strokes


def load_anime_sketches(limit: int = 1000):
    cache_path = os.path.join(SAVE_DIR, "anime_cache_v3.pt")
    if os.path.exists(cache_path):
        print(f"Загружаю кэш из {cache_path}...")
        return torch.load(cache_path, weights_only=False)

    ds = load_dataset("ComputerVisionAnimeProject/AnimeFaceColorization", split="train", streaming=True)
    samples = []
    pbar = tqdm(total=limit, desc="Vectorizing Anime Portraits")

    for row in ds:
        img = row.get("sketch") or row.get("image")
        if img is None:
            continue
        strokes = image_to_anime_strokes(img, max_tokens=230, min_tokens=20)
        if strokes is not None:
            samples.append((strokes, 0, 0))
            pbar.update(1)
        if len(samples) >= limit:
            break

    pbar.close()
    torch.save(samples, cache_path)
    print(f"Кэш сохранён навсегда в {cache_path}")
    return samples


class AnimeVAEDataset(Dataset):
    def __init__(self, samples, max_len: int = 260, augment: bool = True):
        self.samples = samples
        self.max_len = max_len
        self.augment = augment
        self.tokenizer = VectorStrokeTokenizer()

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _augment(strokes: list[dict]) -> list[dict]:
        scale = random.uniform(0.94, 1.05)
        angle = math.radians(random.uniform(-4.0, 4.0))
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        flip_x = -1.0 if random.random() < 0.5 else 1.0

        def rot(vx: float, vy: float):
            vx *= flip_x * scale
            vy *= scale
            return vx * cos_a - vy * sin_a, vx * sin_a + vy * cos_a

        out = []
        for s in strokes:
            ns = dict(s)
            ns["dx"], ns["dy"] = rot(s["dx"], s["dy"])
            if s["cmd"] == "bezier":
                ns["c1x"], ns["c1y"] = rot(s["c1x"], s["c1y"])
                ns["c2x"], ns["c2y"] = rot(s["c2x"], s["c2y"])
            out.append(ns)
        return out

    def __getitem__(self, idx: int):
        strokes = self.samples[idx][0]
        if self.augment:
            strokes = self._augment(strokes)
        return self.tokenizer.encode_strokes(strokes, max_len=self.max_len)


def collate_fn(batch):
    cmds, cont = zip(*batch)
    return (
        pad_sequence(cmds, batch_first=True, padding_value=CMD_PAD),
        pad_sequence(cont, batch_first=True, padding_value=0.0),
    )


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = os.path.join(SAVE_DIR, "checkpoints")
    prev_dir = os.path.join(SAVE_DIR, "previews")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(prev_dir, exist_ok=True)
    print(f"Все файлы сохраняются в: {SAVE_DIR}")

    samples = load_anime_sketches(limit=1000)
    dataset = AnimeVAEDataset(samples, max_len=260, augment=True)
    loader = DataLoader(
        dataset, batch_size=48, shuffle=True, collate_fn=collate_fn,
        num_workers=2, pin_memory=(device == "cuda"),
    )

    model = VectorArtistVAE(
        d_model=256, nhead=8, enc_layers=4, dec_layers=6,
        z_dim=128, num_mem_tokens=8, num_mixtures=24, max_len=260,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.01)
    epochs = 60
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loader))
    tokenizer = VectorStrokeTokenizer()

    ref_cmds, ref_cont = tokenizer.encode_strokes(samples[0][0], max_len=260)
    ref_cmds_b = ref_cmds.unsqueeze(0).to(device)
    ref_cont_b = ref_cont.unsqueeze(0).to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        kl_weight = min(0.003, 0.0002 + (epoch / 40.0) * 0.0028)
        total_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}")

        for cmds, cont in pbar:
            cmds, cont = cmds.to(device), cont.to(device)
            optimizer.zero_grad()
            loss, metrics = model.compute_loss(cmds, cont, kl_weight=kl_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += metrics["loss"]
            pbar.set_postfix(
                loss=f"{metrics['loss']:.3f}",
                mdn=f"{metrics['mdn']:.3f}",
                kl=f"{metrics['kl']:.1f}",
            )

        if epoch % 10 == 0 or epoch == 1:
            print(f"[Epoch {epoch}] Avg Loss: {total_loss / len(loader):.4f} | KL_w={kl_weight:.4f}")

        if epoch in (1, 15, 30, 45, 60):
            torch.save(model.state_dict(), os.path.join(ckpt_dir, f"vae_v51_ep{epoch}.pt"))
            model.eval()
            with torch.no_grad():
                mu_ref, _ = model.encode_latent(ref_cmds_b, ref_cont_b)
                r_cmds, r_cont = model.generate(z=mu_ref, max_steps=235, temperature=0.35, device=device)
                g_cmds, g_cont = model.generate(z=None, max_steps=235, temperature=0.45, z_scale=0.75, device=device)

            with open(os.path.join(prev_dir, f"vae_recon_ep{epoch}.svg"), "w", encoding="utf-8") as f:
                f.write(tokenizer.tokens_to_svg(r_cmds, r_cont, animate=False))
            with open(os.path.join(prev_dir, f"vae_gen_ep{epoch}_timelapse.svg"), "w", encoding="utf-8") as f:
                f.write(tokenizer.tokens_to_svg(g_cmds, g_cont, animate=True, step_sec=0.04))


if __name__ == "__main__":
    train()