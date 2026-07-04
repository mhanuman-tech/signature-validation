import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import cv2
import os
import joblib
import numpy as np
from src.verify import verify_with_refs
from src.preprocess import preprocess_image   # ✅ added import for preprocessing


class SignatureVerifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Signature Verification System")
        self.root.geometry("950x700")
        self.root.configure(bg="#dce6f5")

        # ----------------------------
        # Variables
        # ----------------------------
        self.selected_image_path = None
        self.person_id = tk.StringVar()

        # ----------------------------
        # Title
        # ----------------------------
        header = tk.Label(
            self.root, text="Signature Verification System",
            font=("Arial Rounded MT Bold", 22), bg="#3b5998", fg="white", pady=15
        )
        header.pack(fill=tk.X)

        # ----------------------------
        # Search Frame
        # ----------------------------
        search_frame = tk.Frame(self.root, bg="#dce6f5")
        search_frame.pack(pady=25)

        tk.Label(search_frame, text="Claimed Person ID:", font=("Arial", 13, "bold"), bg="#dce6f5").grid(row=0, column=0, padx=8, pady=5)

        self.search_entry = ttk.Combobox(search_frame, textvariable=self.person_id, font=("Arial", 12), width=25)
        self.search_entry['values'] = [f"person00{i}" for i in range(1, 10)]
        self.search_entry.set("person001")
        self.search_entry.grid(row=0, column=1, padx=10, pady=5)

        # ----------------------------
        # Upload Options
        # ----------------------------
        button_frame = tk.Frame(self.root, bg="#dce6f5")
        button_frame.pack(pady=10)

        browse_btn = tk.Button(button_frame, text="Browse Image", command=self.browse_image,
                               font=("Arial", 12, "bold"), bg="#4CAF50", fg="white", width=15, relief="raised")
        browse_btn.grid(row=0, column=0, padx=10)

        capture_btn = tk.Button(button_frame, text="Capture via Camera", command=self.capture_image,
                                font=("Arial", 12, "bold"), bg="#2196F3", fg="white", width=18, relief="raised")
        capture_btn.grid(row=0, column=1, padx=10)

        # ----------------------------
        # Preview Frame
        # ----------------------------
        preview_frame = tk.Frame(self.root, bg="#dce6f5")
        preview_frame.pack(pady=20)

        tk.Label(preview_frame, text="Query Signature:", font=("Arial", 14, "bold"), bg="#dce6f5").pack()

        self.image_label = tk.Label(preview_frame, bg="#f1f3f6", width=400, height=250, relief="ridge", bd=2)
        self.image_label.pack(pady=10)

        # ----------------------------
        # Verify Button
        # ----------------------------
        verify_btn = tk.Button(self.root, text="Verify Signature", command=self.verify_signature,
                               font=("Arial", 14, "bold"), bg="#FF7043", fg="white", width=20, relief="raised")
        verify_btn.pack(pady=10)

        # ----------------------------
        # Result Section
        # ----------------------------
        self.result_label = tk.Label(self.root, text="", font=("Arial Black", 18), bg="#dce6f5")
        self.result_label.pack(pady=5)

        self.match_label = tk.Label(self.root, text="", font=("Arial", 14, "bold"), bg="#dce6f5")
        self.match_label.pack(pady=5)

    # ----------------------------
    # Browse Image
    # ----------------------------
    def browse_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.png;*.jpg;*.jpeg")])
        if path:
            self.selected_image_path = path
            self.display_image(path)

    # ----------------------------
    # Capture Image via Camera
    # ----------------------------
    def capture_image(self):
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            messagebox.showerror("Error", "Unable to access the camera.")
            return

        messagebox.showinfo("Camera", "Press SPACE to capture and ESC to exit camera.")

        while True:
            ret, frame = cam.read()
            cv2.imshow("Capture Signature", frame)
            key = cv2.waitKey(1)
            if key % 256 == 27:  # ESC
                break
            elif key % 256 == 32:  # SPACE
                path = "captured_signature.png"
                cv2.imwrite(path, frame)
                self.selected_image_path = path
                self.display_image(path)
                break

        cam.release()
        cv2.destroyAllWindows()

    # ----------------------------
    # Display Selected Image
    # ----------------------------
    def display_image(self, path):
        img = Image.open(path)
        img = img.resize((400, 250))
        photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=photo)
        self.image_label.image = photo

    # ----------------------------
    # Verify Signature
    # ----------------------------
    def verify_signature(self):
        if not self.selected_image_path:
            messagebox.showwarning("Warning", "Please upload or capture a query signature first.")
            return

        person = self.person_id.get().strip()
        if not person:
            messagebox.showwarning("Warning", "Please select or enter a valid Person ID.")
            return

        try:
            # ✅ Step 1: Preprocess uploaded image before verification
            preprocessed_path = preprocess_image(self.selected_image_path)

            # ✅ Step 2: Verify with preprocessed image
            result = verify_with_refs(person, preprocessed_path)

            # ✅ Handle different result formats
            score, genuine = 0.0, False

            if isinstance(result, dict):
                score = result.get("score", 0.0)
                decision = result.get("decision", "")
                genuine = str(decision).lower().startswith("gen")

            elif isinstance(result, tuple) and len(result) == 2:
                score, genuine = result

            elif isinstance(result, (list, np.ndarray)):
                score = float(result[0])
                genuine = score > 0.5

            elif isinstance(result, (int, float, np.floating)):
                score = float(result)
                genuine = score > 0.5

            elif isinstance(result, str):
                score = float(result.strip().replace('[', '').replace(']', ''))
                genuine = score > 0.5

            else:
                raise ValueError(f"Unsupported result type: {type(result)}")

            # ✅ Step 3: Display results
            match_percent = round(float(score) * 100, 2)
            self.match_label.config(text=f"Match Confidence: {match_percent}%", fg="#000000")

            if genuine:
                self.result_label.config(text="Genuine Signature ✅", fg="#2E7D32")
            else:
                self.result_label.config(text="Forged Signature ❌", fg="#C62828")

        except Exception as e:
            messagebox.showerror("Error", f"Verification failed:\n{e}")


# ----------------------------
# Run App
# ----------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = SignatureVerifierApp(root)
    root.mainloop()
