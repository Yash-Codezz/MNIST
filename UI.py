# ============================== Importing Libraries ==============================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2" 
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk
from scipy import ndimage

try:
    from keras.models import load_model
except ImportError:
    try:
        from tensorflow.keras.models import load_model
    except ImportError:
        load_model = None


# ============================== Configuration & Class Labels ==============================

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

PREVIEW_SIZE = 280
MODEL_INPUT_SIZE = 28
ANIMATION_INTERVAL_MS = 16  # ~60 FPS

MODEL_OPTIONS = (
    ("CNN", "CNN Model.keras"),
    ("ANN", "ANN Model.keras"),
)


class FashionMNISTApp:
    """Tkinter photo-upload UI with live animated probability bars for Fashion-MNIST."""

    def __init__(self, root: tk.Tk, models_dir: str) -> None:
        self.root = root
        self.root.title("Fashion-MNIST Classifier")
        self.root.configure(bg="#121214")
        self.root.resizable(False, False)

        self.models_dir = models_dir
        self._models: dict[str, object] = {}
        self.available_models = [
            (key, os.path.join(models_dir, filename))
            for key, filename in MODEL_OPTIONS
            if os.path.exists(os.path.join(models_dir, filename))
        ]
        if not self.available_models:
            expected = "\n".join(os.path.join(models_dir, fn) for _, fn in MODEL_OPTIONS)
            messagebox.showerror(
                "Model Not Found",
                f"Could not find any trained model in:\n{models_dir}\n\nExpected:\n{expected}",
            )
            raise SystemExit(1)

        self.active_model_key = self.available_models[0][0]
        self.model = self._get_or_load_model(self.active_model_key)

        self.loaded_image: Image.Image | None = None
        self._loaded_sample_28: np.ndarray | None = None
        self._photo_ref = None
        self._has_image = False
        self.sample_sketches = self._load_sample_sketches()

        self.target_probs = np.zeros(len(CLASS_NAMES), dtype=np.float32)
        self.current_probs = np.zeros(len(CLASS_NAMES), dtype=np.float32)

        self._build_ui()
        self._animate_bars()


    # === Model & Sample Loading ==============================

    def _get_or_load_model(self, model_key: str):
        if model_key in self._models:
            return self._models[model_key]

        model_path = dict(self.available_models)[model_key]
        loaded = self._load_keras_model(model_path)
        self._models[model_key] = loaded
        return loaded

    @staticmethod
    def _load_keras_model(model_path: str):
        if load_model is None:
            messagebox.showerror(
                "Missing Dependency",
                "TensorFlow / Keras is not installed in this Python environment.\n\n"
                "Run this script using the Python environment where TensorFlow/Keras is installed, "
                "or install it with:\n  pip install tensorflow",
            )
            raise SystemExit(1)

        if not os.path.exists(model_path):
            messagebox.showerror(
                "Model Not Found",
                f"Could not find trained model at:\n{model_path}",
            )
            raise SystemExit(1)

        return load_model(model_path)

    @staticmethod
    def _load_sample_sketches() -> dict[int, np.ndarray]:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        sample_path = os.path.join(base_dir, "samples", "sample_sketches.npz")
        if not os.path.exists(sample_path):
            return {}
        data = np.load(sample_path)
        return {
            idx: data[f"cls_{idx}"]
            for idx in range(len(CLASS_NAMES))
            if f"cls_{idx}" in data
        }


    # === UI Layout ==============================

    def _build_ui(self) -> None:
        main_frame = tk.Frame(self.root, bg="#121214", padx=24, pady=24)
        main_frame.pack(fill="both", expand=True)

        # Header
        header_row = tk.Frame(main_frame, bg="#121214")
        header_row.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 14))

        header = tk.Label(
            header_row,
            text="Fashion-MNIST Classifier",
            font=("Segoe UI", 15, "bold"),
            fg="#F4F4F5",
            bg="#121214",
        )
        header.pack(side="left")

        model_switch = tk.Frame(header_row, bg="#121214")
        model_switch.pack(side="right")

        tk.Label(
            model_switch,
            text="Model:",
            font=("Segoe UI", 9),
            fg="#A1A1AA",
            bg="#121214",
        ).pack(side="left", padx=(0, 8))

        self.model_buttons: dict[str, tk.Button] = {}
        for key, _ in self.available_models:
            btn = tk.Button(
                model_switch,
                text=key,
                command=lambda k=key: self._select_model(k),
                font=("Segoe UI", 9, "bold"),
                relief="flat",
                padx=12,
                pady=4,
                cursor="hand2",
            )
            btn.pack(side="left", padx=(4, 0))
            self.model_buttons[key] = btn
        self._update_model_buttons()

        # Left Panel: Clothing Photo Preview + Controls
        left_card = tk.Frame(
            main_frame, bg="#1C1C20", padx=18, pady=18, highlightbackground="#2C2C32", highlightthickness=1
        )
        left_card.grid(row=1, column=0, sticky="n", padx=(0, 18))

        tk.Label(
            left_card,
            text="Clothing photo",
            font=("Segoe UI", 10, "bold"),
            fg="#E4E4E7",
            bg="#1C1C20",
        ).pack(anchor="w", pady=(0, 10))

        self.photo_box = tk.Canvas(
            left_card,
            width=PREVIEW_SIZE,
            height=PREVIEW_SIZE,
            bg="#141417",
            highlightbackground="#323238",
            highlightthickness=1,
        )
        self.photo_box.pack()
        self._draw_placeholder()

        # Bottom controls + 28x28 model input preview
        bottom_frame = tk.Frame(left_card, bg="#1C1C20")
        bottom_frame.pack(fill="x", pady=(12, 0))

        upload_btn = tk.Button(
            bottom_frame,
            text="Upload Photo",
            command=self.upload_photo,
            font=("Segoe UI", 9, "bold"),
            fg="#121214",
            bg="#F4F4F5",
            activebackground="#E4E4E7",
            activeforeground="#121214",
            relief="flat",
            padx=16,
            pady=6,
            cursor="hand2",
        )
        upload_btn.pack(side="left")

        clear_btn = tk.Button(
            bottom_frame,
            text="Clear",
            command=self.clear_photo,
            font=("Segoe UI", 9, "bold"),
            fg="#E4E4E7",
            bg="#27272C",
            activebackground="#323238",
            activeforeground="#F4F4F5",
            relief="flat",
            padx=14,
            pady=6,
            cursor="hand2",
        )
        clear_btn.pack(side="left", padx=(8, 0))

        preview_wrap = tk.Frame(bottom_frame, bg="#1C1C20")
        preview_wrap.pack(side="right")

        tk.Label(
            preview_wrap,
            text="28×28 input",
            font=("Segoe UI", 8),
            fg="#A1A1AA",
            bg="#1C1C20",
        ).pack()

        self.preview_label = tk.Label(
            preview_wrap,
            bg="#000000",
            highlightbackground="#323238",
            highlightthickness=1,
        )
        self.preview_label.pack()
        self._update_preview(Image.new("L", (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), 0))

        # Right Panel: Prediction Banner + Live Animated Probability Bars
        right_card = tk.Frame(
            main_frame, bg="#1C1C20", padx=18, pady=18, highlightbackground="#2C2C32", highlightthickness=1
        )
        right_card.grid(row=1, column=1, sticky="nsew")

        self.pred_title = tk.Label(
            right_card,
            text="Upload a photo to predict",
            font=("Segoe UI", 13, "bold"),
            fg="#A1A1AA",
            bg="#1C1C20",
            width=26,
            anchor="w",
        )
        self.pred_title.pack(fill="x", pady=(0, 2))

        self.pred_sub = tk.Label(
            right_card,
            text="Confidence: —",
            font=("Segoe UI", 9),
            fg="#71717A",
            bg="#1C1C20",
            anchor="w",
        )
        self.pred_sub.pack(fill="x", pady=(0, 14))

        self.bar_width = 230
        self.row_height = 29
        bars_height = len(CLASS_NAMES) * self.row_height + 6

        self.bars_canvas = tk.Canvas(
            right_card,
            width=390,
            height=bars_height,
            bg="#1C1C20",
            highlightthickness=0,
        )
        self.bars_canvas.pack(fill="both", expand=True)

        self.bar_rects = []
        self.bar_pct_texts = []
        self.bar_name_texts = []

        label_x = 4
        bar_x = 95

        for idx, name in enumerate(CLASS_NAMES):
            y_center = idx * self.row_height + self.row_height // 2
            y0 = y_center - 7
            y1 = y_center + 7

            name_id = self.bars_canvas.create_text(
                label_x,
                y_center,
                text=name,
                anchor="w",
                font=("Segoe UI", 9),
                fill="#A1A1AA",
            )
            self.bars_canvas.create_rectangle(
                bar_x, y0, bar_x + self.bar_width, y1, fill="#27272C", outline=""
            )
            fill_id = self.bars_canvas.create_rectangle(
                bar_x, y0, bar_x, y1, fill="#3F3F46", outline=""
            )
            pct_id = self.bars_canvas.create_text(
                bar_x + self.bar_width + 10,
                y_center,
                text="0.0%",
                anchor="w",
                font=("Consolas", 9),
                fill="#71717A",
            )

            self.bar_name_texts.append(name_id)
            self.bar_rects.append((fill_id, bar_x, y0, y1))
            self.bar_pct_texts.append(pct_id)

        # Sample Presets Strip
        if self.sample_sketches:
            samples_card = tk.Frame(
                main_frame,
                bg="#1C1C20",
                padx=18,
                pady=14,
                highlightbackground="#2C2C32",
                highlightthickness=1,
            )
            samples_card.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(16, 0))

            tk.Label(
                samples_card,
                text="Or try a sample item",
                font=("Segoe UI", 9, "bold"),
                fg="#E4E4E7",
                bg="#1C1C20",
            ).pack(anchor="w", pady=(0, 8))

            btn_grid = tk.Frame(samples_card, bg="#1C1C20")
            btn_grid.pack(fill="x")

            for idx, name in enumerate(CLASS_NAMES):
                btn = tk.Button(
                    btn_grid,
                    text=name,
                    command=lambda c=idx: self._load_sample(c),
                    font=("Segoe UI", 9),
                    fg="#E4E4E7",
                    bg="#27272C",
                    activebackground="#323238",
                    activeforeground="#F4F4F5",
                    relief="flat",
                    padx=10,
                    pady=5,
                    cursor="hand2",
                )
                btn.grid(row=idx // 5, column=idx % 5, padx=4, pady=4, sticky="ew")
                btn_grid.columnconfigure(idx % 5, weight=1)


    # === Photo Upload & Preprocessing ==============================

    def _draw_placeholder(self) -> None:
        self.photo_box.delete("all")
        self.photo_box.create_text(
            PREVIEW_SIZE // 2,
            PREVIEW_SIZE // 2 - 10,
            text="No photo selected",
            font=("Segoe UI", 10, "bold"),
            fill="#A1A1AA",
        )
        self.photo_box.create_text(
            PREVIEW_SIZE // 2,
            PREVIEW_SIZE // 2 + 12,
            text="Click 'Upload Photo' below",
            font=("Segoe UI", 9),
            fill="#71717A",
        )

    def upload_photo(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select a clothing photo",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.webp *.bmp"),
                ("All files", "*.*"),
            ],
        )
        if not file_path:
            return

        try:
            img = Image.open(file_path).convert("RGB")
        except Exception as exc:
            messagebox.showerror("Image Error", f"Could not open image:\n{exc}")
            return

        self.loaded_image = img
        self._loaded_sample_28 = None
        self._has_image = True

        self._display_photo(img)
        self._run_prediction()

    def _display_photo(self, img: Image.Image) -> None:
        w, h = img.size
        scale = min((PREVIEW_SIZE - 16) / w, (PREVIEW_SIZE - 16) / h)
        disp_w = max(1, int(round(w * scale)))
        disp_h = max(1, int(round(h * scale)))
        resized = img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)

        self._photo_ref = ImageTk.PhotoImage(resized)
        self.photo_box.delete("all")
        self.photo_box.create_image(
            PREVIEW_SIZE // 2, PREVIEW_SIZE // 2, anchor="center", image=self._photo_ref
        )

    def _preprocess_photo(self, img: Image.Image) -> tuple[np.ndarray, Image.Image]:
        """Turn a plain-background photo into a Fashion-MNIST style 28x28 input."""
        rgb = np.asarray(img, dtype=np.float32)
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        bg = np.median(border, axis=0)

        # Anything clearly different from the background colour is the item
        mask = np.linalg.norm(rgb - bg, axis=2) > 30
        mask = ndimage.binary_fill_holes(ndimage.binary_closing(mask, iterations=2))

        gray = np.asarray(img.convert("L"), dtype=np.float32)
        if bg.mean() > 40:
            # Coloured or light background: draw the item bright on black, keeping some texture
            gray = 100.0 + 0.6 * gray
        out = np.where(mask, gray, 0.0).clip(0, 255).astype(np.uint8)

        cleaned = Image.fromarray(out)
        box = cleaned.getbbox()
        if box:
            cleaned = cleaned.crop(box)

        # Fit the longer side to 24 px and centre it on a 28x28 black canvas
        w, h = cleaned.size
        scale = min(24 / w, 24 / h)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        resized = cleaned.resize((new_w, new_h), Image.Resampling.LANCZOS)

        centered = Image.new("L", (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), 0)
        centered.paste(resized, ((MODEL_INPUT_SIZE - new_w) // 2, (MODEL_INPUT_SIZE - new_h) // 2))

        x_input = np.asarray(centered, dtype=np.float32) / 255.0
        return x_input, centered

    def _format_model_input(self, grid_28: np.ndarray) -> np.ndarray:
        """Reshape a 28x28 normalized array to match the active model's input shape."""
        input_shape = getattr(self.model, "input_shape", None)
        if isinstance(input_shape, tuple) and len(input_shape) == 4:
            return grid_28.reshape(1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 1)
        return grid_28.reshape(1, MODEL_INPUT_SIZE * MODEL_INPUT_SIZE)

    def _update_model_buttons(self) -> None:
        for key, btn in self.model_buttons.items():
            is_active = key == self.active_model_key
            btn.configure(
                bg="#F4F4F5" if is_active else "#27272C",
                fg="#121214" if is_active else "#E4E4E7",
                activebackground="#E4E4E7" if is_active else "#323238",
                activeforeground="#121214" if is_active else "#F4F4F5",
            )

    def _select_model(self, model_key: str) -> None:
        if model_key == self.active_model_key:
            return
        self.active_model_key = model_key
        self.model = self._get_or_load_model(model_key)
        self._update_model_buttons()
        if self._has_image:
            self._run_prediction()

    def _update_preview(self, img_28: Image.Image) -> None:
        preview = img_28.resize((56, 56), Image.Resampling.NEAREST)
        self._preview_photo = ImageTk.PhotoImage(preview)
        self.preview_label.configure(image=self._preview_photo)


    # === Live Prediction & Bar Animation ==============================

    def _run_prediction(self) -> None:
        if not self._has_image:
            return

        if self._loaded_sample_28 is not None:
            centered_28 = Image.fromarray(self._loaded_sample_28)
            grid_28 = self._loaded_sample_28.astype(np.float32) / 255.0
        elif self.loaded_image is not None:
            grid_28, centered_28 = self._preprocess_photo(self.loaded_image)
        else:
            return

        self._update_preview(centered_28)

        x_input = self._format_model_input(grid_28)
        raw_probs = self.model(x_input, training=False).numpy()[0].astype(np.float32)
        total = float(raw_probs.sum())
        if total > 0.0 and abs(total - 1.0) > 1e-3:
            probs = raw_probs / total
        else:
            probs = raw_probs
        self.target_probs = probs

        top_idx = int(np.argmax(probs))
        top_conf = float(probs[top_idx]) * 100.0
        self.pred_title.configure(text=CLASS_NAMES[top_idx], fg="#F4F4F5")
        self.pred_sub.configure(text=f"{self.active_model_key} Confidence: {top_conf:.1f}%")

    def _animate_bars(self) -> None:
        diff = self.target_probs - self.current_probs
        if np.any(np.abs(diff) > 0.001):
            self.current_probs += diff * 0.28
        else:
            self.current_probs = self.target_probs.copy()

        top_idx = int(np.argmax(self.current_probs)) if self._has_image else -1

        for idx, ((fill_id, bar_x, y0, y1), pct_id, name_id) in enumerate(
            zip(self.bar_rects, self.bar_pct_texts, self.bar_name_texts)
        ):
            prob = float(np.clip(self.current_probs[idx], 0.0, 1.0))
            fill_x = bar_x + int(round(prob * self.bar_width))
            self.bars_canvas.coords(fill_id, bar_x, y0, fill_x, y1)

            is_top = idx == top_idx and prob > 0.01
            bar_color = "#F4F4F5" if is_top else "#71717A" if prob > 0.10 else "#3F3F46"
            text_color = "#F4F4F5" if is_top else "#A1A1AA"
            font_spec = ("Segoe UI", 9, "bold") if is_top else ("Segoe UI", 9)

            self.bars_canvas.itemconfigure(fill_id, fill=bar_color)
            self.bars_canvas.itemconfigure(name_id, fill=text_color, font=font_spec)
            self.bars_canvas.itemconfigure(
                pct_id, text=f"{prob * 100:5.1f}%", fill=text_color
            )

        self.root.after(ANIMATION_INTERVAL_MS, self._animate_bars)


    # === Reset & Sample Presets ==============================

    def _load_sample(self, cls_id: int) -> None:
        sample = self.sample_sketches.get(cls_id)
        if sample is None:
            return

        img_28 = Image.fromarray(sample)
        self.loaded_image = img_28.convert("RGB")
        self._loaded_sample_28 = sample
        self._has_image = True

        self._display_photo(img_28.resize((PREVIEW_SIZE, PREVIEW_SIZE), Image.Resampling.BILINEAR))
        self._run_prediction()

    def clear_photo(self) -> None:
        self.loaded_image = None
        self._loaded_sample_28 = None
        self._photo_ref = None
        self._has_image = False
        self.target_probs = np.zeros(len(CLASS_NAMES), dtype=np.float32)

        self._draw_placeholder()
        self._update_preview(Image.new("L", (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), 0))
        self.pred_title.configure(text="Upload a photo to predict", fg="#A1A1AA")
        self.pred_sub.configure(text="Confidence: —")


# ============================== Application Entry Point ==============================
def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")

    root = tk.Tk()
    FashionMNISTApp(root, models_dir)
    root.mainloop()


if __name__ == "__main__":
    main()