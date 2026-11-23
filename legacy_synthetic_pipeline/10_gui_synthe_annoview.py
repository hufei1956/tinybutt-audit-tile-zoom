import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

try:
    from PIL import Image, ImageDraw, ImageTk
except Exception:  # pragma: no cover
    Image = None
    ImageDraw = None
    ImageTk = None


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except Exception:
        return default


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class SyntheAnnoViewerApp:
    def __init__(self, root: tk.Tk, ann_path: Path, img_dir: Path) -> None:
        if Image is None or ImageTk is None or ImageDraw is None:
            raise RuntimeError("缺少Pillow。请先安装 pillow 后再运行。")

        self.root = root
        self.root.title("Synthe Annotation Viewer")

        self.ann_path = ann_path
        self.img_dir = img_dir
        self.dataset_dir = ann_path.parent

        self.data = _load_json(self.ann_path)
        self.images = self.data.get("images", [])
        self.annotations = self.data.get("annotations", [])

        self.image_by_id: Dict[int, Dict[str, Any]] = {}
        self.image_id_by_name: Dict[str, int] = {}
        for img in self.images:
            img_id = _safe_int(img.get("id"))
            name = str(img.get("file_name", ""))
            if img_id <= 0 or not name:
                continue
            self.image_by_id[img_id] = img
            self.image_id_by_name[name] = img_id

        self.anns_by_image_id: Dict[int, List[Dict[str, Any]]] = {}
        for ann in self.annotations:
            img_id = _safe_int(ann.get("image_id"))
            if img_id <= 0:
                continue
            self.anns_by_image_id.setdefault(img_id, []).append(ann)

        self.display_mode = tk.StringVar(value="bbox")
        self.status_text = tk.StringVar(value="")

        self._left_tk_img: Optional[ImageTk.PhotoImage] = None
        self._right_tk_img: Optional[ImageTk.PhotoImage] = None
        self._last_left_size: Tuple[int, int] = (0, 0)
        self._last_right_size: Tuple[int, int] = (0, 0)
        self._selected_name: Optional[str] = None

        self._build_ui()
        self._populate_list()
        self._bind_events()

        if self.listbox.size() > 0:
            self.listbox.selection_set(0)
            self._on_select()

    def _build_ui(self) -> None:
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)

        left_panel = ttk.Frame(self.root, padding=8)
        left_panel.grid(row=0, column=0, sticky="nsw")

        main_panel = ttk.Frame(self.root, padding=8)
        main_panel.grid(row=0, column=1, sticky="nsew")
        main_panel.rowconfigure(1, weight=1)
        main_panel.columnconfigure(0, weight=1)
        main_panel.columnconfigure(1, weight=1)

        ttk.Label(left_panel, text="图片列表").grid(row=0, column=0, sticky="w")

        self.listbox = tk.Listbox(left_panel, width=32, height=30, exportselection=False)
        scrollbar = ttk.Scrollbar(left_panel, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scrollbar.set)
        self.listbox.grid(row=1, column=0, sticky="nsw")
        scrollbar.grid(row=1, column=1, sticky="ns")

        controls = ttk.Frame(main_panel)
        controls.grid(row=0, column=0, columnspan=2, sticky="ew")
        controls.columnconfigure(4, weight=1)

        ttk.Label(controls, text="显示方式:").grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(controls, text="BBox", variable=self.display_mode, value="bbox", command=self._refresh).grid(
            row=0, column=1, padx=(6, 0), sticky="w"
        )
        ttk.Radiobutton(
            controls, text="Segmentation", variable=self.display_mode, value="segmentation", command=self._refresh
        ).grid(row=0, column=2, padx=(6, 0), sticky="w")

        ttk.Label(controls, textvariable=self.status_text).grid(row=0, column=4, sticky="e")

        self.canvas_left = tk.Canvas(main_panel, bg="black", highlightthickness=1, highlightbackground="#444")
        self.canvas_right = tk.Canvas(main_panel, bg="black", highlightthickness=1, highlightbackground="#444")
        self.canvas_left.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        self.canvas_right.grid(row=1, column=1, sticky="nsew", padx=(6, 0))

        ttk.Label(main_panel, text="原图").grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Label(main_panel, text="标注可视化").grid(row=2, column=1, sticky="w", pady=(6, 0))

    def _bind_events(self) -> None:
        self.listbox.bind("<<ListboxSelect>>", lambda _e: self._on_select())
        self.canvas_left.bind("<Configure>", lambda _e: self._refresh())
        self.canvas_right.bind("<Configure>", lambda _e: self._refresh())

    def _populate_list(self) -> None:
        names = sorted(self.image_id_by_name.keys())
        for n in names:
            self.listbox.insert(tk.END, n)

    def _on_select(self) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        name = str(self.listbox.get(sel[0]))
        self._selected_name = name
        self._refresh()

    def _resolve_image_path(self, name: str) -> Path:
        img_id = self.image_id_by_name.get(name)
        if img_id is not None:
            img = self.image_by_id.get(img_id) or {}
            rel = img.get("relative_path")
            if isinstance(rel, str) and rel.strip():
                rel = rel.replace("\\", "/")
                return self.dataset_dir.joinpath(*rel.split("/"))
        return self.img_dir / name

    def _fit_to_canvas(self, img: Image.Image, canvas_w: int, canvas_h: int) -> Tuple[Image.Image, float]:
        canvas_w = max(1, int(canvas_w))
        canvas_h = max(1, int(canvas_h))
        w, h = img.size
        if w <= 0 or h <= 0:
            return img, 1.0
        scale = min(canvas_w / w, canvas_h / h)
        scale = float(_clamp(scale, 0.01, 64.0))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = img.resize((new_w, new_h), resample=Image.BILINEAR)
        return resized, scale

    def _draw_overlays(
        self, base: Image.Image, anns: List[Dict[str, Any]], scale: float, mode: str
    ) -> Image.Image:
        out = base.copy()
        draw = ImageDraw.Draw(out)
        color = (255, 0, 0)
        width = max(1, int(round(2 * scale)))

        if mode == "bbox":
            for ann in anns:
                bbox = ann.get("bbox")
                if not isinstance(bbox, list) or len(bbox) < 4:
                    continue
                x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                x1 = x * scale
                y1 = y * scale
                x2 = (x + w) * scale
                y2 = (y + h) * scale
                draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
            return out

        for ann in anns:
            seg = ann.get("segmentation")
            if not isinstance(seg, list):
                continue
            for poly in seg:
                if not isinstance(poly, list) or len(poly) < 6:
                    continue
                pts = []
                for i in range(0, len(poly), 2):
                    px = float(poly[i]) * scale
                    py = float(poly[i + 1]) * scale
                    pts.append((px, py))
                if len(pts) >= 3:
                    draw.line(pts + [pts[0]], fill=color, width=width)
        return out

    def _refresh(self) -> None:
        if not self._selected_name:
            return

        name = self._selected_name
        img_id = self.image_id_by_name.get(name)
        if img_id is None:
            return

        img_path = self._resolve_image_path(name)
        if not img_path.exists():
            self.status_text.set(f"找不到图片: {img_path}")
            return

        anns = self.anns_by_image_id.get(img_id, [])
        mode = self.display_mode.get()
        self.status_text.set(f"{name} | ann={len(anns)} | mode={mode}")

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            self.status_text.set(f"图片读取失败: {type(e).__name__}")
            return

        left_w = max(1, int(self.canvas_left.winfo_width()))
        left_h = max(1, int(self.canvas_left.winfo_height()))
        right_w = max(1, int(self.canvas_right.winfo_width()))
        right_h = max(1, int(self.canvas_right.winfo_height()))

        left_img, left_scale = self._fit_to_canvas(img, left_w, left_h)
        right_img, right_scale = self._fit_to_canvas(img, right_w, right_h)
        right_img = self._draw_overlays(right_img, anns, right_scale, mode)

        self._left_tk_img = ImageTk.PhotoImage(left_img)
        self._right_tk_img = ImageTk.PhotoImage(right_img)

        self.canvas_left.delete("all")
        self.canvas_right.delete("all")

        self.canvas_left.create_image(left_w // 2, left_h // 2, image=self._left_tk_img, anchor="center")
        self.canvas_right.create_image(right_w // 2, right_h // 2, image=self._right_tk_img, anchor="center")


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    ann_path = repo_root / "3_Synthesis" / "annotations_synthe.json"
    img_dir = repo_root / "3_Synthesis" / "image"

    if not ann_path.exists():
        messagebox.showerror("错误", f"找不到标注文件: {ann_path}")
        sys.exit(1)
    if not img_dir.exists():
        messagebox.showerror("错误", f"找不到图片目录: {img_dir}")
        sys.exit(1)

    root = tk.Tk()
    try:
        app = SyntheAnnoViewerApp(root=root, ann_path=ann_path, img_dir=img_dir)
    except Exception as e:
        messagebox.showerror("错误", str(e))
        raise
    root.mainloop()


if __name__ == "__main__":
    main()
