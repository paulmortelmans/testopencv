"""Tkinter-interface: foto openen, bewerking kiezen, parameters instellen, live voorbeeld."""
from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2 as cv
from PIL import Image, ImageTk

from .operations import CATEGORIES, OPERATIONS, Operation, Param, UserError
from .session import Session

VIEW_NA = "Na"
VIEW_VOOR = "Voor"
VIEW_BEIDE = "Voor | Na"

AFBEELDINGEN = [("Afbeeldingen", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("Alle bestanden", "*.*")]


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Foto verbeteren – OpenCV")
        self.root.geometry("1450x880")
        self.root.minsize(1000, 600)

        self.session = Session()
        self.op: Operation | None = None
        self.vars: dict[str, tuple[Param, tk.Variable]] = {}
        self.result = None          # laatste voorbeeldresultaat
        self.error: str | None = None
        self.buttons: dict[str, tk.Button] = {}

        self._queue: queue.Queue = queue.Queue()
        self._job = None            # geplande voorbeeldberekening (debounce)
        self._redraw_job = None
        self._gen = 0
        self._busy = False
        self._pending = False
        self._applying = False
        self._photos: list[ImageTk.PhotoImage] = []

        self.view = tk.StringVar(value=VIEW_NA)
        self.full_res = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Open een foto om te beginnen (Ctrl+O).")

        self._build()
        self._bind_keys()
        self.root.after(50, self._poll)

    # ------------------------------------------------------------------ opbouw
    def _build(self) -> None:
        style = ttk.Style(self.root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        elif "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Kop.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Titel.TLabel", font=("Segoe UI", 12, "bold"))
        style.configure("Grijs.TLabel", foreground="#666666")

        # Werkbalk
        bar = ttk.Frame(self.root, padding=(6, 4))
        bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(bar, text="Openen…", command=self.open_file).pack(side=tk.LEFT)
        ttk.Button(bar, text="Opslaan als…", command=self.save_file).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        self.apply_btn = ttk.Button(bar, text="Toepassen", command=self.apply)
        self.apply_btn.pack(side=tk.LEFT)
        ttk.Button(bar, text="Ongedaan maken", command=self.undo).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(bar, text="Terug naar origineel", command=self.reset).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(bar, text="Stappen exporteren…", command=self.export_steps).pack(side=tk.LEFT, padx=(4, 0))
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        ttk.Label(bar, text="Weergave:").pack(side=tk.LEFT)
        cb = ttk.Combobox(bar, textvariable=self.view, values=[VIEW_NA, VIEW_VOOR, VIEW_BEIDE],
                          state="readonly", width=10)
        cb.pack(side=tk.LEFT, padx=(4, 0))
        cb.bind("<<ComboboxSelected>>", lambda e: self._redraw())
        ttk.Checkbutton(bar, text="Voorbeeld op volle resolutie", variable=self.full_res,
                        command=self._full_res_changed).pack(side=tk.LEFT, padx=(12, 0))

        # Statusbalk
        ttk.Label(self.root, textvariable=self.status, relief=tk.SUNKEN, anchor="w",
                  padding=(6, 2)).pack(side=tk.BOTTOM, fill=tk.X)

        panes = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True)

        panes.add(self._build_functions(panes), weight=0)

        self.canvas = tk.Canvas(panes, bg="#2b2b2b", highlightthickness=0)
        self.canvas.bind("<Configure>", lambda e: self._schedule_redraw())
        panes.add(self.canvas, weight=1)

        panes.add(self._build_right(panes), weight=0)

    def _build_functions(self, parent) -> ttk.Frame:
        frame = ttk.Frame(parent, width=250)
        canvas = tk.Canvas(frame, width=240, highlightthickness=0)
        sb = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas, padding=(6, 6))
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win, width=e.width))
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        def wheel(event):
            canvas.yview_scroll(int(-event.delta / 120) or (-1 if event.delta > 0 else 1), "units")
        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", wheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))

        for cat in CATEGORIES:
            ttk.Label(inner, text=cat, style="Kop.TLabel").pack(anchor="w", pady=(8, 2))
            for op in [o for o in OPERATIONS if o.category == cat]:
                tekst = op.name + ("  (n.v.t.)" if op.unavailable_reason() else "")
                b = tk.Button(inner, text=tekst, anchor="w", relief=tk.GROOVE, padx=6,
                              command=lambda o=op: self.select(o))
                if op.unavailable_reason():
                    b.configure(fg="#999999")
                b.pack(fill=tk.X, pady=1)
                self.buttons[op.key] = b
        self._btn_bg = next(iter(self.buttons.values())).cget("bg")
        return frame

    def _build_right(self, parent) -> ttk.Frame:
        right = ttk.Frame(parent, width=340, padding=(6, 6))

        box = ttk.LabelFrame(right, text="Bewerking", padding=6)
        box.pack(fill=tk.X)
        self.op_title = ttk.Label(box, text="Geen bewerking gekozen", style="Titel.TLabel")
        self.op_title.pack(anchor="w")
        self.op_desc = ttk.Label(box, text="Kies links een functie.", wraplength=310, justify=tk.LEFT)
        self.op_desc.pack(anchor="w", pady=(2, 0))
        self.op_cv = ttk.Label(box, text="", style="Grijs.TLabel", wraplength=310, justify=tk.LEFT)
        self.op_cv.pack(anchor="w", pady=(2, 4))

        self.params_frame = ttk.Frame(box)
        self.params_frame.pack(fill=tk.X)

        knoppen = ttk.Frame(box)
        knoppen.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(knoppen, text="Standaardwaarden", command=self.reset_params).pack(side=tk.LEFT)
        ttk.Button(knoppen, text="Toepassen", command=self.apply).pack(side=tk.RIGHT)

        steps = ttk.LabelFrame(right, text="Toegepaste stappen", padding=6)
        steps.pack(fill=tk.X, pady=(8, 0))
        self.steps_list = tk.Listbox(steps, height=7, activestyle="none")
        self.steps_list.pack(fill=tk.X)

        info = ttk.LabelFrame(right, text="Info", padding=6)
        info.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.info_text = tk.Text(info, height=12, wrap="word", font=("Consolas", 9), state=tk.DISABLED)
        self.info_text.pack(fill=tk.BOTH, expand=True)
        return right

    def _bind_keys(self) -> None:
        self.root.bind("<Control-o>", lambda e: self.open_file())
        self.root.bind("<Control-s>", lambda e: self.save_file())
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.bind("<Control-Return>", lambda e: self.apply())

    # ----------------------------------------------------- bewerking kiezen
    def select(self, op: Operation | None) -> None:
        if self.op is not None and self.op.key in self.buttons:
            self.buttons[self.op.key].configure(relief=tk.GROOVE, bg=self._btn_bg)
        self.op = op
        self.result = None
        self.error = None
        for w in self.params_frame.winfo_children():
            w.destroy()
        self.vars.clear()

        if op is None:
            self.op_title.configure(text="Geen bewerking gekozen")
            self.op_desc.configure(text="Kies links een functie.")
            self.op_cv.configure(text="")
            self._set_info("")
            self._redraw()
            return

        self.buttons[op.key].configure(relief=tk.SUNKEN, bg="#cde4ff")
        self.op_title.configure(text=op.name)
        self.op_desc.configure(text=op.description)
        self.op_cv.configure(text=f"OpenCV: {op.opencv}" if op.opencv else "")
        for p in op.params:
            self._param_widget(p)
        reason = op.unavailable_reason()
        if reason:
            self._set_info(reason)
            self.status.set(f"{op.name} is niet beschikbaar.")
        if self.session.loaded:
            self.request_preview(0)

    def _param_widget(self, p: Param) -> None:
        row = ttk.Frame(self.params_frame)
        row.pack(fill=tk.X, pady=2)
        if p.kind in ("int", "float"):
            ttk.Label(row, text=p.label).pack(anchor="w")
            var: tk.Variable = tk.DoubleVar(value=p.default)
            res = p.step or (1 if p.kind == "int" else 0.01)
            tk.Scale(row, from_=p.min, to=p.max, resolution=res, orient=tk.HORIZONTAL, variable=var,
                     showvalue=True, command=lambda _v: self._changed()).pack(fill=tk.X)
        elif p.kind == "choice":
            ttk.Label(row, text=p.label).pack(anchor="w")
            var = tk.StringVar(value=p.default)
            cb = ttk.Combobox(row, textvariable=var, values=p.choices, state="readonly")
            cb.pack(fill=tk.X)
            cb.bind("<<ComboboxSelected>>", lambda e: self._changed())
        elif p.kind == "bool":
            var = tk.BooleanVar(value=p.default)
            ttk.Checkbutton(row, text=p.label, variable=var, command=self._changed).pack(anchor="w")
        else:  # file
            ttk.Label(row, text=p.label).pack(anchor="w")
            var = tk.StringVar(value=p.default)
            sub = ttk.Frame(row)
            sub.pack(fill=tk.X)
            ttk.Entry(sub, textvariable=var, state="readonly").pack(side=tk.LEFT, fill=tk.X, expand=True)
            ttk.Button(sub, text="…", width=3, command=lambda v=var: self._pick_file(v)).pack(side=tk.LEFT)
        if p.help:
            ttk.Label(row, text=p.help, style="Grijs.TLabel", wraplength=310, justify=tk.LEFT).pack(anchor="w")
        self.vars[p.key] = (p, var)

    def _pick_file(self, var: tk.StringVar) -> None:
        path = filedialog.askopenfilename(title="Modelbestand kiezen",
                                          filetypes=[("TensorFlow-model", "*.pb"), ("Alle bestanden", "*.*")])
        if path:
            var.set(path)
            self._changed()

    def values(self) -> dict:
        return {k: var.get() for k, (p, var) in self.vars.items()}

    def reset_params(self) -> None:
        for p, var in self.vars.values():
            var.set(p.default)
        self._changed()

    def _changed(self) -> None:
        self.request_preview()

    # ---------------------------------------------------- live voorbeeld
    def request_preview(self, delay: int = 120) -> None:
        if self._job is not None:
            self.root.after_cancel(self._job)
        self._job = self.root.after(delay, self._start_preview)

    def _start_preview(self) -> None:
        self._job = None
        if not self.session.loaded or self.op is None or self._applying:
            self._redraw()
            return
        if self._busy:
            self._pending = True
            return
        self._busy = True
        self._gen += 1
        self.status.set(f"{self.op.name}: voorbeeld berekenen…")
        args = (self._gen, "preview", self.op, self.values(), self.session.preview_base())
        threading.Thread(target=self._worker, args=args, daemon=True).start()

    def _worker(self, gen, kind, op, params, image) -> None:
        t0 = time.perf_counter()
        res, err = None, None
        try:
            res = op.run(image, params)
        except UserError as e:
            err = str(e)
        except Exception as e:  # noqa: BLE001 – elke fout netjes tonen i.p.v. crashen
            err = f"{type(e).__name__}: {e}"
        self._queue.put((gen, kind, op, params, res, err, time.perf_counter() - t0))

    def _poll(self) -> None:
        try:
            while True:
                self._handle(*self._queue.get_nowait())
        except queue.Empty:
            pass
        self.root.after(40, self._poll)

    def _handle(self, gen, kind, op, params, res, err, dt) -> None:
        if kind == "apply":
            self._finish_apply(op, params, res, err, dt)
            return
        self._busy = False
        if gen == self._gen and op is self.op and not self._applying:
            self.result, self.error = res, err
            if err:
                self._set_info(err)
                self.status.set(f"{op.name}: fout – zie Info")
            else:
                self._set_info(res.info)
                schaal = self.session.preview_scale()
                extra = f"  (voorbeeld op {schaal:.0%} van de volle resolutie)" if schaal < 1 else ""
                self.status.set(f"{op.name}: {dt * 1000:.0f} ms{extra}")
            self._redraw()
        if self._pending:
            self._pending = False
            self.request_preview(0)

    def _full_res_changed(self) -> None:
        if not self.session.loaded:
            return
        self.session.set_full_res_preview(self.full_res.get())
        if self.op:
            self.request_preview(0)
        else:
            self._redraw()

    # ---------------------------------------------- toepassen / geschiedenis
    def apply(self) -> None:
        if not self.session.loaded:
            messagebox.showinfo("Toepassen", "Open eerst een foto.")
            return
        if self.op is None:
            messagebox.showinfo("Toepassen", "Kies eerst een bewerking.")
            return
        if self._applying:
            return
        self._applying = True
        self.apply_btn.state(["disabled"])
        self.status.set(f"{self.op.name} toepassen op volle resolutie…")
        self.root.configure(cursor="watch")
        args = (0, "apply", self.op, self.values(), self.session.working)
        threading.Thread(target=self._worker, args=args, daemon=True).start()

    def _finish_apply(self, op, params, res, err, dt) -> None:
        self._applying = False
        self.apply_btn.state(["!disabled"])
        self.root.configure(cursor="")
        if err:
            messagebox.showerror("Toepassen mislukt", err)
            self.status.set(f"{op.name}: niet toegepast")
            return
        step = self.session.commit(op, params, res)
        self._refresh_steps()
        self.select(None)
        h, w = self.session.working.shape[:2]
        self.status.set(f"Toegepast in {dt:.1f} s: {step.label()}  –  {w} × {h} px")
        if res.info:
            self._set_info(res.info)

    def undo(self) -> None:
        if not self.session.can_undo():
            self.status.set("Niets om ongedaan te maken.")
            return
        self.session.undo()
        self._after_history_change("Laatste stap ongedaan gemaakt.")

    def reset(self) -> None:
        if not self.session.loaded:
            return
        if self.session.steps and not messagebox.askyesno("Terug naar origineel",
                                                          "Alle toegepaste stappen verwijderen?"):
            return
        self.session.reset()
        self._after_history_change("Terug naar de originele foto.")

    def _after_history_change(self, msg: str) -> None:
        self._refresh_steps()
        self.result = None
        self.status.set(msg)
        if self.op:
            self.request_preview(0)
        else:
            self._redraw()

    def _refresh_steps(self) -> None:
        self.steps_list.delete(0, tk.END)
        for i, s in enumerate(self.session.steps, start=1):
            self.steps_list.insert(tk.END, f"{i}. {s.label()}")

    # ------------------------------------------------------------ bestanden
    def open_file(self) -> None:
        path = filedialog.askopenfilename(title="Foto openen", filetypes=AFBEELDINGEN)
        if not path:
            return
        try:
            self.session.load(path)
        except UserError as e:
            messagebox.showerror("Openen mislukt", str(e))
            return
        self.session.set_full_res_preview(self.full_res.get())
        self._refresh_steps()
        self.result = None
        h, w = self.session.working.shape[:2]
        self.root.title(f"Foto verbeteren – {os.path.basename(path)}")
        self.status.set(f"{os.path.basename(path)} geopend: {w} × {h} px")
        if self.op:
            self.request_preview(0)
        else:
            self._redraw()

    def save_file(self) -> None:
        if not self.session.loaded:
            messagebox.showinfo("Opslaan", "Open eerst een foto.")
            return
        if self.op is not None and not messagebox.askokcancel(
                "Opslaan", f"'{self.op.name}' is nog niet toegepast en wordt niet mee opgeslagen.\n"
                           "Klik eerst op 'Toepassen' als je die wel wilt bewaren.\n\nToch opslaan?"):
            return
        stam = os.path.splitext(os.path.basename(self.session.path or "foto"))[0]
        path = filedialog.asksaveasfilename(
            title="Opslaan als", initialfile=f"{stam}_verbeterd.jpg", defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png"), ("TIFF", "*.tif"), ("BMP", "*.bmp"), ("WebP", "*.webp")])
        if not path:
            return
        try:
            self.session.save(path)
        except UserError as e:
            messagebox.showerror("Opslaan mislukt", str(e))
            return
        self.status.set(f"Opgeslagen: {path}")

    def export_steps(self) -> None:
        if not self.session.steps:
            messagebox.showinfo("Stappen exporteren", "Er zijn nog geen toegepaste stappen.")
            return
        path = filedialog.asksaveasfilename(title="Stappen exporteren", defaultextension=".json",
                                            initialfile="stappen.json", filetypes=[("JSON", "*.json")])
        if path:
            self.session.export_steps(path)
            self.status.set(f"Stappen opgeslagen: {path}")

    # --------------------------------------------------------------- tekenen
    def _set_info(self, text: str) -> None:
        self.info_text.configure(state=tk.NORMAL)
        self.info_text.delete("1.0", tk.END)
        self.info_text.insert("1.0", text or "")
        self.info_text.configure(state=tk.DISABLED)

    def _schedule_redraw(self) -> None:
        if self._redraw_job is not None:
            self.root.after_cancel(self._redraw_job)
        self._redraw_job = self.root.after(40, self._redraw)

    def _photo(self, img, max_w: int, max_h: int) -> ImageTk.PhotoImage:
        h, w = img.shape[:2]
        s = min(max_w / w, max_h / h)
        pil = Image.fromarray(cv.cvtColor(img, cv.COLOR_BGR2RGB))
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        pil = pil.resize((nw, nh), Image.Resampling.NEAREST if s > 2 else Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(pil)
        self._photos.append(photo)  # referentie bewaren, anders verdwijnt het beeld
        return photo

    def _redraw(self) -> None:
        self._redraw_job = None
        c = self.canvas
        c.delete("all")
        self._photos.clear()
        cw, ch = max(c.winfo_width(), 50), max(c.winfo_height(), 50)
        if not self.session.loaded:
            c.create_text(cw // 2, ch // 2, fill="#bbbbbb", font=("Segoe UI", 14),
                          text="Open een foto via 'Openen…' (Ctrl+O)")
            return
        voor = self.session.preview_base()
        na = self.result.image if (self.op is not None and self.result is not None) else voor
        modus = self.view.get()
        pad = 10
        if modus == VIEW_BEIDE:
            half = (cw - 3 * pad) // 2
            for i, (img, label) in enumerate(((voor, "Voor"), (na, "Na"))):
                ph = self._photo(img, half, ch - 2 * pad - 20)
                x = pad + i * (half + pad) + half // 2
                c.create_image(x, ch // 2 + 10, image=ph, anchor="center")
                c.create_text(x, pad + 6, text=label, fill="#ffffff", font=("Segoe UI", 10, "bold"))
        else:
            img = voor if modus == VIEW_VOOR else na
            ph = self._photo(img, cw - 2 * pad, ch - 2 * pad)
            c.create_image(cw // 2, ch // 2, image=ph, anchor="center")
        if self.op is not None and self.error:
            c.create_rectangle(0, 0, cw, 28, fill="#7a1f1f", outline="")
            c.create_text(8, 14, anchor="w", fill="#ffffff", font=("Segoe UI", 9),
                          text=f"{self.op.name}: {self.error[:160]}")


def main() -> None:
    try:  # scherpe weergave op Windows-schermen met schaalfactor
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()
