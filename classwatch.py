import cv2
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO

# ── Model ──────────────────────────────────────────────────────────────
model = YOLO("yolov8n-pose.pt")

# Behavior colors  (BGR for OpenCV, hex for Tkinter)
COLORS_BGR = {
    "Raising Hand": (0,   255, 100),
    "Sleeping":     (0,   0,   255),
    "Standing":     (255, 200, 0  ),
    "Using Phone":  (0,   140, 255),
    "Sitting":      (200, 200, 200),
}
COLORS_HEX = {
    "Raising Hand": "#00ff64",
    "Sleeping":     "#ff3333",
    "Standing":     "#ffc800",
    "Using Phone":  "#ff8c00",
    "Sitting":      "#cccccc",
}

# ── Behavior classifier ────────────────────────────────────────────────
def classify_behavior(kp, box_h, frame_h):
    nose  = kp[0];  l_sh = kp[5];  r_sh = kp[6]
    l_wr  = kp[9];  r_wr = kp[10]
    l_hi  = kp[11]; r_hi = kp[12]

    sh_y  = (l_sh[1] + r_sh[1]) / 2
    hi_y  = (l_hi[1] + r_hi[1]) / 2
    torso = hi_y - sh_y

    # Guard: skip rule checks if keypoints are missing/invalid
    if torso <= 0 or sh_y <= 0:
        return "Sitting"

    # --- Raising Hand: either wrist is above the shoulder ---
    if l_wr[1] < sh_y - 0.2 * torso or r_wr[1] < sh_y - 0.2 * torso:
        return "Raising Hand"

    # --- Using Phone: both wrists are close together near the lap/torso
    #     (person looking down, hands in front at mid-body level) ---
    wrists_close    = abs(l_wr[0] - r_wr[0]) < 0.4 * box_h   # wrists near each other horizontally
    wrists_mid_body = sh_y < l_wr[1] < hi_y + 0.3 * torso    # wrists between shoulder and hip
    head_bowed      = nose[1] > sh_y - 0.1 * torso            # nose not high above shoulders
    if wrists_close and wrists_mid_body and head_bowed:
        return "Using Phone"

    # --- Sleeping: nose has dropped to or below shoulder level ---
    if nose[1] > sh_y + 0.4 * torso:
        return "Sleeping"

    # --- Standing: bounding box is tall relative to frame ---
    if box_h > 0.65 * frame_h:
        return "Standing"

    return "Sitting"

# ── Main App ───────────────────────────────────────────────────────────
class ClassWatchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ClassWatch — Behavior Detector")
        self.root.configure(bg="#1a1a2e")
        self.root.resizable(True, True)

        self.running = False
        self.paused  = False
        self.cap     = None
        self.source  = 0          # default: webcam

        self._build_ui()

    # ── UI Layout ──────────────────────────────────────────────────────
    def _build_ui(self):
        # ---- Top bar ----
        top = tk.Frame(self.root, bg="#16213e", pady=8)
        top.pack(fill="x")

        tk.Label(top, text="🎓 ClassWatch", font=("Courier", 16, "bold"),
                 bg="#16213e", fg="#00e5ff").pack(side="left", padx=16)

        tk.Button(top, text="📂 Open Video", command=self._open_file,
                  bg="#0f3460", fg="white", relief="flat",
                  padx=10, pady=4).pack(side="right", padx=8)

        tk.Button(top, text="📷 Use Webcam", command=self._use_webcam,
                  bg="#0f3460", fg="white", relief="flat",
                  padx=10, pady=4).pack(side="right", padx=4)

        # ---- Middle: video + stats side by side ----
        middle = tk.Frame(self.root, bg="#1a1a2e")
        middle.pack(fill="both", expand=True, padx=12, pady=8)

        # Video canvas
        self.canvas = tk.Canvas(middle, bg="#000000",
                                width=760, height=450,
                                highlightthickness=1,
                                highlightbackground="#00e5ff")
        self.canvas.pack(side="left", fill="both", expand=True)

        # Stats panel
        stats = tk.Frame(middle, bg="#16213e", width=200)
        stats.pack(side="right", fill="y", padx=(10, 0))
        stats.pack_propagate(False)

        tk.Label(stats, text="LIVE STATS", font=("Courier", 11, "bold"),
                 bg="#16213e", fg="#00e5ff").pack(pady=(16, 8))

        self.stat_vars = {}
        for label, key in [
            ("Total",      "total"),
            ("Engaged",    "engaged"),
            ("Distracted", "distracted"),
            ("Engaged %",  "pct"),
        ]:
            row = tk.Frame(stats, bg="#16213e")
            row.pack(fill="x", padx=12, pady=4)
            tk.Label(row, text=label, font=("Courier", 9),
                     bg="#16213e", fg="#888888", anchor="w").pack(side="left")
            var = tk.StringVar(value="—")
            tk.Label(row, textvariable=var, font=("Courier", 13, "bold"),
                     bg="#16213e", fg="white", anchor="e").pack(side="right")
            self.stat_vars[key] = var

        tk.Frame(stats, bg="#2a2a4a", height=1).pack(fill="x", padx=12, pady=12)

        # Per-behavior counts
        tk.Label(stats, text="BEHAVIORS", font=("Courier", 10, "bold"),
                 bg="#16213e", fg="#00e5ff").pack(pady=(0, 6))

        self.behavior_vars = {}
        for b in COLORS_HEX:
            row = tk.Frame(stats, bg="#16213e")
            row.pack(fill="x", padx=12, pady=3)
            tk.Label(row, text="●", font=("Courier", 10),
                     bg="#16213e", fg=COLORS_HEX[b]).pack(side="left")
            tk.Label(row, text=b, font=("Courier", 9),
                     bg="#16213e", fg="#aaaaaa", anchor="w").pack(side="left", padx=4)
            var = tk.StringVar(value="0")
            tk.Label(row, textvariable=var, font=("Courier", 11, "bold"),
                     bg="#16213e", fg="white", anchor="e").pack(side="right")
            self.behavior_vars[b] = var

        # ---- Bottom controls ----
        bottom = tk.Frame(self.root, bg="#16213e", pady=8)
        bottom.pack(fill="x")

        self.btn_start = tk.Button(bottom, text="▶  Start",
                                   command=self._start,
                                   bg="#00b894", fg="white",
                                   font=("Courier", 11, "bold"),
                                   relief="flat", padx=20, pady=6)
        self.btn_start.pack(side="left", padx=12)

        self.btn_pause = tk.Button(bottom, text="⏸  Pause",
                                   command=self._pause,
                                   bg="#0f3460", fg="white",
                                   font=("Courier", 11), relief="flat",
                                   padx=14, pady=6, state="disabled")
        self.btn_pause.pack(side="left", padx=4)

        tk.Button(bottom, text="⏹  Stop", command=self._stop,
                  bg="#d63031", fg="white",
                  font=("Courier", 11), relief="flat",
                  padx=14, pady=6).pack(side="left", padx=4)

        self.status_var = tk.StringVar(value="Ready — choose a source and press Start")
        tk.Label(bottom, textvariable=self.status_var,
                 font=("Courier", 9), bg="#16213e",
                 fg="#555588").pack(side="right", padx=16)

    # ── Source selection ───────────────────────────────────────────────
    def _open_file(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Select a video file",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv"),
                ("All files",   "*.*")
            ]
        )
        if not path:
            return
        if not os.path.isfile(path):
            messagebox.showerror("Error", f"File not found:\n{path}")
            return
        self.source = path
        self.status_var.set(f"Source: {os.path.basename(path)}")

    def _use_webcam(self):
        self.source = 0
        self.status_var.set("Source: Webcam")

    # ── Start / Pause / Stop ───────────────────────────────────────────
    def _start(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            self.status_var.set("Error: Could not open source.")
            return
        self.running = True
        self.paused  = False
        self.btn_start.config(state="disabled")
        self.btn_pause.config(state="normal")
        self.status_var.set("Running...")
        threading.Thread(target=self._loop, daemon=True).start()

    def _pause(self):
        self.paused = not self.paused
        self.btn_pause.config(text="▶  Resume" if self.paused else "⏸  Pause")
        self.status_var.set("Paused" if self.paused else "Running...")

    def _stop(self):
        self.running = False
        self.paused  = False
        if self.cap:
            self.cap.release()
        self.btn_start.config(state="normal")
        self.btn_pause.config(state="disabled", text="⏸  Pause")
        self.canvas.delete("all")
        for v in self.stat_vars.values():    v.set("—")
        for v in self.behavior_vars.values(): v.set("0")
        self.status_var.set("Stopped")

    # ── Detection loop (runs in background thread) ─────────────────────
    def _loop(self):
        while self.running:
            if self.paused:
                continue

            ret, frame = self.cap.read()
            if not ret:
                self.status_var.set("End of video / no frame.")
                break

            frame_h = frame.shape[0]
            results  = model(frame, verbose=False)

            counts = {b: 0 for b in COLORS_BGR}

            for r in results:
                for i, box in enumerate(r.boxes):
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    box_h = y2 - y1
                    conf  = float(box.conf[0])

                    kp    = r.keypoints.xy[i].tolist()
                    label = classify_behavior(kp, box_h, frame_h)
                    counts[label] += 1

                    color = COLORS_BGR[label]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label} {conf:.2f}",
                                (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            # Minimal on-frame HUD
            engaged    = counts["Raising Hand"] + counts["Sitting"] + counts["Standing"]
            distracted = counts["Sleeping"]     + counts["Using Phone"]
            total      = engaged + distracted
            pct        = int(engaged / total * 100) if total else 0

            hud = [
                f"Total   : {total}",
                f"Engaged : {engaged}",
                f"Distract: {distracted}",
                f"Engaged%: {pct}%",
            ]
            for idx, line in enumerate(hud):
                cv2.putText(frame, line, (10, 25 + idx * 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Update Tkinter stats panel
            self.stat_vars["total"].set(str(total))
            self.stat_vars["engaged"].set(str(engaged))
            self.stat_vars["distracted"].set(str(distracted))
            self.stat_vars["pct"].set(f"{pct}%")
            for b, v in self.behavior_vars.items():
                v.set(str(counts.get(b, 0)))

            # Push frame to Tkinter canvas
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img   = Image.fromarray(rgb)
            cw    = self.canvas.winfo_width()
            ch    = self.canvas.winfo_height()
            img   = img.resize((cw, ch), Image.BILINEAR)
            photo = ImageTk.PhotoImage(img)
            self.canvas.create_image(0, 0, anchor="nw", image=photo)
            self.canvas.image = photo   # prevent garbage collection

        self.running = False
        self.btn_start.config(state="normal")
        self.btn_pause.config(state="disabled", text="⏸  Pause")


# ── Entry point ────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app  = ClassWatchApp(root)
    root.mainloop()