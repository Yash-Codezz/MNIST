# ============================== Importing Libraries ==============================

import os
import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np

from model import Neural_Network


# ============================== Digit Recognizer GUI ==============================

class DigitRecognizerApp:
    CANVAS_SIZE = 280
    BRUSH_RADIUS = 5

    # Initializing Window & State:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.root.title("Digit Recognizer")
        self.root.resizable(False, False)

        # Backing PIL image (black background, white strokes) for accurate 28x28 preprocessing
        self.image = Image.new("L", (self.CANVAS_SIZE, self.CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.last_pos = None

        # Animated probability state
        self.target_probs = np.zeros(10, dtype=np.float64)
        self.display_probs = np.zeros(10, dtype=np.float64)
        self.has_drawing = False

        self._build_ui()
        self._animate_bars()

    # Building UI Layout:
    def _build_ui(self):
        container = tk.Frame(self.root, padx=20, pady=20)
        container.pack()

        # Row 0: Full heading centered across both columns
        tk.Label(
            container,
            text="Digit Classifier [0 - 9]",
            font=("Times New Roman", 18, "bold"),
        ).grid(row=0, column=0, columnspan=2, pady=(0, 14))

        # Row 1: Drawing canvas (left) and animated probability bars (right)
        canvas_border = tk.Frame(container, bg="#94a3b8", padx=1, pady=1)
        canvas_border.grid(row=1, column=0, padx=(0, 24), sticky="n")

        self.canvas = tk.Canvas(
            canvas_border,
            width=self.CANVAS_SIZE,
            height=self.CANVAS_SIZE,
            bg="#000000",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack()

        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        self.bar_width = 210
        self.bar_height = 18
        self.bars_canvas = tk.Canvas(
            container,
            width=300,
            height=self.CANVAS_SIZE,
            highlightthickness=0,
        )
        self.bars_canvas.grid(row=1, column=1, sticky="n", pady=1)

        # Row 2: Clear button below the drawing canvas
        self.clear_btn = tk.Button(
            container,
            text="Clear",
            command=self.clear_canvas,
            font=("Times New Roman", 12, "bold"),
            padx=24,
            pady=6,
            cursor="hand2",
        )
        self.clear_btn.grid(row=2, column=0, padx=(0, 24), pady=(14, 0), sticky="ew")

        self.bar_items = []
        self.pct_items = []
        self.digit_items = []

        row_spacing = 28
        for digit in range(10):
            y_center = 14 + digit * row_spacing
            y0 = y_center - self.bar_height // 2
            y1 = y_center + self.bar_height // 2

            digit_id = self.bars_canvas.create_text(
                12,
                y_center,
                text=str(digit),
                font=("Times New Roman", 12, "bold"),
                fill="#475569",
                anchor="center",
            )
            # Track background
            self.bars_canvas.create_rectangle(
                32,
                y0,
                32 + self.bar_width,
                y1,
                fill="#cbd5e1",
                outline="",
            )
            # Animated fill bar
            bar_id = self.bars_canvas.create_rectangle(
                32,
                y0,
                32,
                y1,
                fill="#1e3a8a",
                outline="",
            )
            pct_id = self.bars_canvas.create_text(
                32 + self.bar_width + 10,
                y_center,
                text="0.0%",
                font=("Times New Roman", 11),
                fill="#475569",
                anchor="w",
            )

            self.digit_items.append(digit_id)
            self.bar_items.append((bar_id, y0, y1))
            self.pct_items.append(pct_id)

    # Mouse Drawing Events:
    def _on_press(self, event):
        self.last_pos = (event.x, event.y)
        self._draw_stroke(event.x, event.y, event.x, event.y)
        self._update_prediction()

    def _on_drag(self, event):
        if self.last_pos is None:
            self.last_pos = (event.x, event.y)
        x0, y0 = self.last_pos
        self._draw_stroke(x0, y0, event.x, event.y)
        self.last_pos = (event.x, event.y)
        self._update_prediction()

    def _on_release(self, _event):
        self.last_pos = None

    # Drawing & Clearing Canvas:
    def _draw_stroke(self, x0, y0, x1, y1):
        r = self.BRUSH_RADIUS
        self.canvas.create_line(
            x0,
            y0,
            x1,
            y1,
            width=r * 2,
            fill="#ffffff",
            capstyle=tk.ROUND,
            smooth=True,
        )
        self.canvas.create_oval(
            x1 - r,
            y1 - r,
            x1 + r,
            y1 + r,
            fill="#ffffff",
            outline="#ffffff",
        )

        # Mirror stroke on the PIL image
        self.draw.line((x0, y0, x1, y1), fill=255, width=r * 2)
        self.draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=255)
        self.has_drawing = True

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.CANVAS_SIZE, self.CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.last_pos = None
        self.has_drawing = False
        self.target_probs = np.zeros(10, dtype=np.float64)

    # Preprocessing Image (MNIST Format):
    def _preprocess_image(self):
        bbox = self.image.getbbox()
        if bbox is None:
            return None

        cropped = self.image.crop(bbox)
        w, h = cropped.size
        scale = 20.0 / max(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        # Center inside a 28x28 canvas, then shift to center of mass (MNIST convention)
        canvas_28 = Image.new("L", (28, 28), 0)
        paste_x = (28 - new_w) // 2
        paste_y = (28 - new_h) // 2
        canvas_28.paste(resized, (paste_x, paste_y))

        arr = np.asarray(canvas_28, dtype=np.float64)
        total = arr.sum()
        if total > 0:
            ys, xs = np.indices(arr.shape)
            cy = (ys * arr).sum() / total
            cx = (xs * arr).sum() / total
            shift_y = int(round(13.5 - cy))
            shift_x = int(round(13.5 - cx))
            arr = self._shift_2d(arr, shift_x, shift_y)

        return (arr / 255.0).reshape(1, 784)

    @staticmethod
    def _shift_2d(arr, dx, dy):
        shifted = np.zeros_like(arr)
        h, w = arr.shape
        src_x0 = max(0, -dx)
        src_x1 = min(w, w - dx)
        src_y0 = max(0, -dy)
        src_y1 = min(h, h - dy)

        dst_x0 = max(0, dx)
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y0 = max(0, dy)
        dst_y1 = dst_y0 + (src_y1 - src_y0)

        if src_x1 > src_x0 and src_y1 > src_y0:
            shifted[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
        return shifted

    # Updating Prediction & Animating Bars:
    def _update_prediction(self):
        x = self._preprocess_image()
        if x is None:
            self.target_probs = np.zeros(10, dtype=np.float64)
            return
        self.target_probs = self.model.predict_proba(x)[0]

    def _animate_bars(self):
        # Smooth exponential ease toward target probabilities
        self.display_probs += (self.target_probs - self.display_probs) * 0.25

        top_digit = int(np.argmax(self.target_probs)) if self.has_drawing else -1

        for digit in range(10):
            prob = float(np.clip(self.display_probs[digit], 0.0, 1.0))
            bar_id, y0, y1 = self.bar_items[digit]
            x1 = 32 + prob * self.bar_width

            is_top = self.has_drawing and digit == top_digit
            bar_color = "#1e3a8a"
            text_color = "#0f172a" if is_top else "#475569"

            self.bars_canvas.coords(bar_id, 32, y0, x1, y1)
            self.bars_canvas.itemconfig(bar_id, fill=bar_color)
            self.bars_canvas.itemconfig(self.digit_items[digit], fill=text_color)
            self.bars_canvas.itemconfig(
                self.pct_items[digit],
                text=f"{prob * 100.0:4.1f}%",
                fill=text_color,
            )

        self.root.after(16, self._animate_bars)


# ============================== Main Execution ==============================

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base_dir)

    model = Neural_Network(hidden_layers=[128])
    model.load()
    root = tk.Tk()
    DigitRecognizerApp(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()
