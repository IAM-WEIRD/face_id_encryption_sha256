#!/usr/bin/env python3
"""
Production-ready FaceNet + AES-GCM directory encryptor with live webcam auth (Tkinter GUI).
Author: Thread-safe Tkinter dialogs with background encryption/decryption.
"""
import os, sys, time, json, struct, secrets, shutil, tarfile, tempfile, threading, hashlib, platform, ctypes, subprocess
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, scrolledtext
import cv2, numpy as np
from PIL import Image
import joblib
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
from cryptography.exceptions import InvalidTag

# ---------------------------
# Config / constants
# ---------------------------
SVM_MODEL_PATH = "svm_classifier.joblib"
ENCODER_PATH = "label_encoder.joblib"
ALLOWED_NAME = "Anish"
CONF_THRESHOLD = 60.0
MAGIC = b'ENC_DIR_V1'
METADATA_LEN_SIZE = 8
DEFAULT_ITER = 300_000
CHUNK = 64 * 1024
GCM_TAG_SIZE = 16

# ---------------------------
# Crypto / utils
# ---------------------------
def log(gui_log, msg):
    print(msg)
    if gui_log:
        gui_log.insert(tk.END, msg + "\n")
        gui_log.see(tk.END)

def derive_key(password: bytes, salt: bytes, iterations=DEFAULT_ITER, length=32) -> bytes:
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=length,
                     salt=salt, iterations=iterations, backend=default_backend())
    return kdf.derive(password)

def sha256_file(path: str, chunk=CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def make_hidden(path: str) -> str:
    system = platform.system()
    if system == "Windows":
        try:
            subprocess.check_call(f'attrib +h "{path}"', shell=True)
        except Exception:
            FILE_ATTRIBUTE_HIDDEN = 0x02
            ctypes.windll.kernel32.SetFileAttributesW(str(path), FILE_ATTRIBUTE_HIDDEN)
        return path
    else:
        parent, name = os.path.split(path)
        if not name.startswith('.'):
            hidden_path = os.path.join(parent, '.' + name)
            try:
                os.rename(path, hidden_path)
                return hidden_path
            except Exception:
                return path
        return path

def create_backup(dir_path: str) -> str:
    parent = os.path.dirname(dir_path)
    name = os.path.basename(dir_path.rstrip(os.sep))
    backup_name = f"{name}_backup_{int(time.time())}"
    backup = os.path.join(parent, backup_name)
    shutil.copytree(dir_path, backup)
    return make_hidden(backup)

def safe_remove(path):
    try:
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)
    except Exception:
        pass

def sha_sidecar_path(enc_file: str) -> str:
    p = Path(enc_file)
    return str(p.with_name("." + p.stem + ".sha256"))

def stream_encrypt(key: bytes, in_path: str, out_path: str, nonce: bytes, metadata: dict):
    cipher = Cipher(algorithms.AES(key), modes.GCM(nonce), backend=default_backend())
    enc = cipher.encryptor()
    metadata_json = json.dumps(metadata).encode()
    with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
        fout.write(MAGIC)
        fout.write(struct.pack(">Q", len(metadata_json)))
        fout.write(metadata_json)
        while True:
            chunk = fin.read(CHUNK)
            if not chunk:
                break
            fout.write(enc.update(chunk))
        fout.write(enc.finalize())
        fout.write(enc.tag)

def stream_decrypt(password: bytes, in_path: str, out_path: str):
    with open(in_path, "rb") as fin:
        if fin.read(len(MAGIC)) != MAGIC:
            raise ValueError("Bad magic header")
        meta_len = struct.unpack(">Q", fin.read(METADATA_LEN_SIZE))[0]
        metadata = json.loads(fin.read(meta_len).decode())
        salt = bytes.fromhex(metadata["salt"])
        nonce = bytes.fromhex(metadata["nonce"])
        iterations = metadata.get("iterations", DEFAULT_ITER)
        key = derive_key(password, salt, iterations)

        fin_pos = fin.tell()
        fin.seek(0, os.SEEK_END)
        total_size = fin.tell()
        cipher_len = total_size - fin_pos - GCM_TAG_SIZE
        fin.seek(fin_pos)

        ciphertext = fin.read(cipher_len)
        tag = fin.read(GCM_TAG_SIZE)

        cipher = Cipher(algorithms.AES(key), modes.GCM(nonce, tag), backend=default_backend())
        dec = cipher.decryptor()
        with open(out_path, "wb") as fout:
            fout.write(dec.update(ciphertext))
            try:
                fout.write(dec.finalize())
            except InvalidTag as e:
                raise InvalidTag("GCM authentication failed") from e
    return metadata

# ---------------------------
# Face recognition setup
# ---------------------------
FACENET = None
MTCNN_MODEL = None
SVM = None
LABEL_ENC = None
device = None
HAAR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def load_face_models(gui_log=None):
    global FACENET, MTCNN_MODEL, SVM, LABEL_ENC, device
    if FACENET is None or MTCNN_MODEL is None:
        import torch
        from facenet_pytorch import MTCNN, InceptionResnetV1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        MTCNN_MODEL = MTCNN(image_size=160, margin=20, device=device, keep_all=False)
        FACENET = InceptionResnetV1(pretrained="vggface2").eval().to(device)
        log(gui_log, f"Loaded facenet-pytorch models on {device}")
    if SVM is None:
        SVM = joblib.load(SVM_MODEL_PATH)
        log(gui_log, f"Loaded SVM model: {SVM_MODEL_PATH}")
    if LABEL_ENC is None:
        LABEL_ENC = joblib.load(ENCODER_PATH)
        log(gui_log, f"Loaded label encoder: {ENCODER_PATH}")

def get_embedding_from_frame(face_bgr):
    import torch
    if MTCNN_MODEL is None or FACENET is None:
        raise RuntimeError("Face models not loaded")
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    face_tensor = MTCNN_MODEL(pil)
    if face_tensor is None:
        raise ValueError("No face detected")
    face_tensor = face_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        emb = FACENET(face_tensor)
    return emb.cpu().numpy()[0]

def recognize_embedding(embedding):
    emb = embedding.reshape(1, -1)
    yhat_class = SVM.predict(emb)
    yhat_prob = SVM.predict_proba(emb)
    class_index = int(yhat_class[0])
    prob = float(np.max(yhat_prob) * 100.0)
    name = LABEL_ENC.inverse_transform([class_index])[0]
    return str(name), prob

def capture_face_and_verify(gui_log=None):
    load_face_models(gui_log)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        log(gui_log, "Cannot open webcam")
        return False, "", 0.0

    verified, recognized, confidence = False, "", 0.0
    log(gui_log, "Starting webcam. Press SPACE to capture, ESC to cancel")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        display = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = HAAR.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80,80))
        if len(faces) > 0:
            x,y,w,h = max(faces, key=lambda r: r[2]*r[3])
            cv2.rectangle(display, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.imshow("Face Verification", display)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == 32:
            face_roi = frame[y:y+h, x:x+w] if len(faces) > 0 else frame
            try:
                emb = get_embedding_from_frame(face_roi)
                recognized, confidence = recognize_embedding(emb)
                log(gui_log, f"Recognized: {recognized} ({confidence:.2f}%)")
                if recognized.lower() == ALLOWED_NAME.lower() and confidence >= CONF_THRESHOLD:
                    verified = True
            except Exception as e:
                log(gui_log, f"Error recognizing face: {e}")
            break
    cap.release()
    cv2.destroyAllWindows()
    return verified, recognized, confidence

# ---------------------------
# Encryption / decryption
# ---------------------------
def encrypt_directory(dir_path, output_file, password: bytes, gui_log=None):
    log(gui_log, f"Creating backup of {dir_path} ...")
    backup = create_backup(dir_path)
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".tar.gz") as tmp_tar:
            tar_path = tmp_tar.name
        with tarfile.open(tar_path, "w:gz") as tf:
            base = os.path.basename(dir_path.rstrip(os.sep))
            tf.add(dir_path, arcname=base)
        sha_orig = sha256_file(tar_path)
        salt = secrets.token_bytes(16)
        nonce = secrets.token_bytes(12)
        key = derive_key(password, salt)
        metadata = {"salt": salt.hex(), "nonce": nonce.hex(), "iterations": DEFAULT_ITER, "sha256": sha_orig}
        tmp_enc = tempfile.NamedTemporaryFile(delete=False, suffix=".bin").name
        stream_encrypt(key, tar_path, tmp_enc, nonce, metadata)
        tmp_dec = tempfile.NamedTemporaryFile(delete=False, suffix=".tar.gz").name
        try:
            stream_decrypt(password, tmp_enc, tmp_dec)
            if sha256_file(tmp_dec) != sha_orig:
                raise ValueError("Checksum mismatch")
        finally:
            safe_remove(tmp_dec)
        shutil.move(tmp_enc, output_file)
        sha_path = sha_sidecar_path(output_file)
        with open(sha_path, "w") as sf:
            sf.write(sha_orig + "\n")
        make_hidden(sha_path)
        safe_remove(tar_path)
        safe_remove(dir_path)
        safe_remove(backup)
        return True
    except Exception as e:
        log(gui_log, f"Error during encryption: {e}")
        return False

def decrypt_to_directory(enc_file, out_dir, password: bytes, gui_log=None):
    tmp_dec = tempfile.NamedTemporaryFile(delete=False, suffix=".tar.gz").name
    try:
        metadata = stream_decrypt(password, enc_file, tmp_dec)
        sha_file = sha_sidecar_path(enc_file)
        if os.path.exists(sha_file):
            with open(sha_file, "r") as sf:
                expected_sha = sf.read().strip().splitlines()[0].strip()
        else:
            expected_sha = metadata.get("sha256")
        if expected_sha and sha256_file(tmp_dec) != expected_sha:
            raise ValueError("SHA mismatch after decryption")
        with tarfile.open(tmp_dec, "r:gz") as tf:
            tf.extractall(path=out_dir)
        return True
    finally:
        safe_remove(tmp_dec)

# ---------------------------
# Thread-safe Tkinter password & face capture callbacks
# ---------------------------
def ask_password_main_thread_callback(prompt, confirm, callback):
    pw = simpledialog.askstring("Password", prompt, show="*")
    if pw and confirm:
        pw2 = simpledialog.askstring("Confirm Password", "Re-enter password:", show="*")
        if pw != pw2:
            messagebox.showerror("Error", "Passwords do not match.")
            pw = None
    callback(pw)

def capture_face_and_verify_callback(gui_log, callback):
    verified, name, prob = capture_face_and_verify(gui_log)
    callback(verified, name, prob)

def threaded_encrypt_safe(dir_path, out_file, gui_log, root):
    def after_capture(verified, name, prob):
        if not verified:
            messagebox.showerror("Access Denied", f"Face not verified. Recognized: {name} ({prob:.2f}%)")
            return
        def after_password(pw):
            if not pw:
                return
            def bg_encrypt():
                ok = encrypt_directory(dir_path, out_file, pw.encode(), gui_log)
                if ok:
                    root.after(0, lambda: messagebox.showinfo("Success", f"Encrypted → {out_file}\nHidden .sha256 created."))
                else:
                    root.after(0, lambda: messagebox.showerror("Error", "Encryption failed. Originals & backup preserved."))
            threading.Thread(target=bg_encrypt, daemon=True).start()
        root.after(0, lambda: ask_password_main_thread_callback("Enter encryption password:", True, after_password))
    root.after(0, lambda: capture_face_and_verify_callback(gui_log, after_capture))

def threaded_decrypt_safe(enc_file, out_dir, gui_log, root):
    def after_capture(verified, name, prob):
        if not verified:
            messagebox.showerror("Access Denied", f"Face not verified. Recognized: {name} ({prob:.2f}%)")
            return
        def after_password(pw):
            if not pw:
                return
            def bg_decrypt():
                try:
                    ok = decrypt_to_directory(enc_file, out_dir, pw.encode(), gui_log)
                    if ok:
                        root.after(0, lambda: messagebox.showinfo("Success", f"Decrypted to {out_dir}"))
                except InvalidTag:
                    root.after(0, lambda: messagebox.showerror("Error", "Wrong password or archive corrupted."))
                except Exception as e:
                    root.after(0, lambda: messagebox.showerror("Error", f"Decryption failed:\n{e}"))
            threading.Thread(target=bg_decrypt, daemon=True).start()
        root.after(0, lambda: ask_password_main_thread_callback("Enter decryption password:", False, after_password))
    root.after(0, lambda: capture_face_and_verify_callback(gui_log, after_capture))

# ---------------------------
# GUI
# ---------------------------
LAST_DIR = os.getcwd()

def on_encrypt_clicked(gui_log, root):
    global LAST_DIR
    dir_path = filedialog.askdirectory(title="Select Directory to Encrypt", initialdir=LAST_DIR)
    if not dir_path:
        return
    LAST_DIR = os.path.dirname(dir_path)
    out_file = filedialog.asksaveasfilename(title="Save Encrypted File", defaultextension=".bin",
                                            filetypes=[("Encrypted Files", ".bin"), ("All Files", ".*")],
                                            initialdir=LAST_DIR)
    if not out_file:
        return
    threaded_encrypt_safe(dir_path, out_file, gui_log, root)

def on_decrypt_clicked(gui_log, root):
    global LAST_DIR
    enc_file = filedialog.askopenfilename(title="Select Encrypted File", filetypes=[("Encrypted Files", ".bin")],
                                          initialdir=LAST_DIR)
    if not enc_file:
        return
    LAST_DIR = os.path.dirname(enc_file)
    out_dir = filedialog.askdirectory(title="Select Output Directory", initialdir=LAST_DIR)
    if not out_dir:
        return
    threaded_decrypt_safe(enc_file, out_dir, gui_log, root)

def main():
    root = tk.Tk()
    root.title("Secure Directory Encryptor (Face + Password)")
    root.geometry("700x420")
    tk.Label(root, text="Secure Directory Encryptor (Live Webcam Authentication + Password)",
             font=("Arial", 13, "bold")).pack(pady=6)
    frame = tk.Frame(root)
    frame.pack(pady=8)
    gui_log = scrolledtext.ScrolledText(root, height=16, width=100)
    gui_log.pack(pady=5)

    tk.Button(frame, text="Encrypt Directory", width=20, command=lambda: on_encrypt_clicked(gui_log, root)).grid(row=0, column=0, padx=10)
    tk.Button(frame, text="Decrypt Directory", width=20, command=lambda: on_decrypt_clicked(gui_log, root)).grid(row=0, column=1, padx=10)

    root.mainloop()

if __name__ == "__main__":
    main()
