#!/usr/bin/env python3
"""Erised: GUI launcher for the MRI CFL/QSM viewers.

Erised is intentionally a thin file-picker front end over ``compareViewer``.
It keeps the reusable viewer classes and command-line workflows in
``compareViewer.py`` while providing a lower-friction way to choose QSM
diagnostic directories, scalar maps, and optional reconstruction CFL files.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt

from compareViewer import (
    CompareViewer,
    MultiMapViewer,
    QSMDiagnosticViewer,
    input_label,
    load_scalar_panel,
    read_cfl,
)


def strip_cfl_suffix(path: str) -> str:
    if path.endswith(".hdr") or path.endswith(".cfl"):
        return os.path.splitext(path)[0]
    return path


def infer_recon_base_from_diagnostic_dir(path: str) -> str | None:
    """Best-effort recon base for local pyMEDI output directories.

    pyMEDI outputs follow:
      qsm_outputs/<patient>/<dataset>_motionN_..._intermediates
      qsm_inputs/<patient>/<dataset>/image.{hdr,cfl}

    MATLAB exports and hand-staged directories may not have a matching source
    reconstruction; in that case this returns ``None`` and the full suite still
    opens without a recon panel.
    """
    norm = os.path.normpath(path)
    parts = norm.split(os.sep)
    try:
        qsm_idx = parts.index("qsm_outputs")
    except ValueError:
        return None
    if len(parts) <= qsm_idx + 2:
        return None
    patient = parts[qsm_idx + 1]
    leaf = parts[-1]
    if leaf.endswith("_intermediates"):
        leaf = leaf[: -len("_intermediates")]
    dataset = leaf.split("_motion", 1)[0] if "_motion" in leaf else leaf
    prefix_parts = parts[:qsm_idx]
    if prefix_parts and prefix_parts[0] == "":
        prefix = os.sep + os.path.join(*prefix_parts[1:]) if len(prefix_parts) > 1 else os.sep
    elif prefix_parts:
        prefix = os.path.join(*prefix_parts)
    else:
        prefix = "."
    candidate = os.path.join(prefix, "qsm_inputs", patient, dataset, "image")
    if os.path.exists(candidate + ".hdr") and os.path.exists(candidate + ".cfl"):
        return candidate
    return None


def launch_file_picker() -> dict:
    """Open the launcher dialog and return a viewer config dictionary."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except Exception as exc:
        raise SystemExit(f"Tk file picker is unavailable in this Python environment: {exc}") from exc

    result = {"cancelled": True}
    root = tk.Tk()
    root.title("Erised MRI Viewer")
    root.geometry("760x520")

    mode_var = tk.StringVar(value="Full QSM suite")
    title_var = tk.StringVar(value="")
    qsm_window_var = tk.StringVar(value="2")
    r2_min_var = tk.StringVar(value="-50")
    r2_max_var = tk.StringVar(value="100")
    vox_x_var = tk.StringVar(value="2")
    vox_y_var = tk.StringVar(value="2")
    vox_z_var = tk.StringVar(value="2")
    recon_var = tk.StringVar(value="")
    infer_recon_var = tk.BooleanVar(value=True)
    paths: list[str] = []

    def refresh_listbox() -> None:
        listbox.delete(0, tk.END)
        for path in paths:
            listbox.insert(tk.END, path)

    def add_directory() -> None:
        directory = filedialog.askdirectory(parent=root, title="Select diagnostic directory")
        if directory:
            paths.append(directory)
            refresh_listbox()

    def add_files() -> None:
        files = filedialog.askopenfilenames(
            parent=root,
            title="Select CFL/HDR files",
            filetypes=(("CFL/HDR files", "*.cfl *.hdr"), ("All files", "*")),
        )
        for filename in files:
            base = strip_cfl_suffix(filename)
            if base not in paths:
                paths.append(base)
        refresh_listbox()

    def remove_selected() -> None:
        selected = list(listbox.curselection())
        for index in reversed(selected):
            del paths[index]
        refresh_listbox()

    def clear_paths() -> None:
        paths.clear()
        refresh_listbox()

    def choose_recon() -> None:
        filename = filedialog.askopenfilename(
            parent=root,
            title="Select optional reconstruction CFL/HDR",
            filetypes=(("CFL/HDR files", "*.cfl *.hdr"), ("All files", "*")),
        )
        if filename:
            recon_var.set(strip_cfl_suffix(filename))

    def clear_recon() -> None:
        recon_var.set("")

    def parse_float(var, name: str) -> float:
        try:
            return float(var.get())
        except ValueError as exc:
            raise ValueError(f"{name} must be numeric") from exc

    def run() -> None:
        try:
            mode = mode_var.get()
            selected = list(paths)
            if mode == "Full QSM suite":
                if len(selected) != 1:
                    raise ValueError("Full QSM suite expects exactly one diagnostic directory.")
            elif mode == "Full QSM suites":
                if len(selected) < 1:
                    raise ValueError("Full QSM suites expects at least one diagnostic directory.")
            elif mode == "Generic 2-file compare":
                if len(selected) != 2:
                    raise ValueError("Generic compare expects exactly two CFL/HDR base paths.")
            else:
                if len(selected) < 2:
                    raise ValueError("Compare modes expect at least two diagnostic directories or map files.")
            result.update({
                "cancelled": False,
                "mode": mode,
                "paths": selected,
                "title": title_var.get().strip(),
                "qsm_window": parse_float(qsm_window_var, "QSM window"),
                "r2_window": (parse_float(r2_min_var, "R2* minimum"), parse_float(r2_max_var, "R2* maximum")),
                "vox": (
                    parse_float(vox_x_var, "Voxel X"),
                    parse_float(vox_y_var, "Voxel Y"),
                    parse_float(vox_z_var, "Voxel Z"),
                ),
                "recon": recon_var.get().strip() or None,
                "infer_recon": bool(infer_recon_var.get()),
            })
        except Exception as exc:
            messagebox.showerror("Viewer setup error", str(exc), parent=root)
            return
        root.destroy()

    def cancel() -> None:
        root.destroy()

    outer = ttk.Frame(root, padding=12)
    outer.pack(fill=tk.BOTH, expand=True)

    ttk.Label(outer, text="Mode").grid(row=0, column=0, sticky="w")
    mode_box = ttk.Combobox(
        outer,
        textvariable=mode_var,
        state="readonly",
        values=("Full QSM suite", "Full QSM suites", "R2* compare", "QSM compare", "R2* + QSM compare", "Generic 2-file compare"),
        width=28,
    )
    mode_box.grid(row=0, column=1, sticky="ew", padx=(8, 0))

    ttk.Label(outer, text="Title").grid(row=1, column=0, sticky="w", pady=(8, 0))
    ttk.Entry(outer, textvariable=title_var).grid(row=1, column=1, columnspan=4, sticky="ew", padx=(8, 0), pady=(8, 0))

    list_frame = ttk.LabelFrame(outer, text="Inputs")
    list_frame.grid(row=2, column=0, columnspan=5, sticky="nsew", pady=(12, 0))
    listbox = tk.Listbox(list_frame, selectmode=tk.EXTENDED, height=10)
    listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=8)
    scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=listbox.yview)
    scrollbar.pack(side=tk.LEFT, fill=tk.Y, pady=8)
    listbox.configure(yscrollcommand=scrollbar.set)
    btn_frame = ttk.Frame(list_frame)
    btn_frame.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=8)
    ttk.Button(btn_frame, text="Add Directory", command=add_directory).pack(fill=tk.X)
    ttk.Button(btn_frame, text="Add CFL/HDR", command=add_files).pack(fill=tk.X, pady=(6, 0))
    ttk.Button(btn_frame, text="Remove", command=remove_selected).pack(fill=tk.X, pady=(18, 0))
    ttk.Button(btn_frame, text="Clear", command=clear_paths).pack(fill=tk.X, pady=(6, 0))

    recon_frame = ttk.LabelFrame(outer, text="Optional reconstruction for Full QSM suite")
    recon_frame.grid(row=3, column=0, columnspan=5, sticky="ew", pady=(12, 0))
    ttk.Entry(recon_frame, textvariable=recon_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0), pady=8)
    ttk.Button(recon_frame, text="Choose", command=choose_recon).pack(side=tk.LEFT, padx=8, pady=8)
    ttk.Button(recon_frame, text="Clear", command=clear_recon).pack(side=tk.LEFT, padx=(0, 8), pady=8)
    ttk.Checkbutton(recon_frame, text="Infer pyMEDI recons", variable=infer_recon_var).pack(side=tk.LEFT, padx=(0, 8), pady=8)

    settings = ttk.LabelFrame(outer, text="Display settings")
    settings.grid(row=4, column=0, columnspan=5, sticky="ew", pady=(12, 0))
    ttk.Label(settings, text="Voxel").grid(row=0, column=0, sticky="w", padx=8, pady=8)
    ttk.Entry(settings, textvariable=vox_x_var, width=6).grid(row=0, column=1)
    ttk.Entry(settings, textvariable=vox_y_var, width=6).grid(row=0, column=2, padx=(4, 0))
    ttk.Entry(settings, textvariable=vox_z_var, width=6).grid(row=0, column=3, padx=(4, 12))
    ttk.Label(settings, text="QSM window").grid(row=0, column=4, sticky="w")
    ttk.Entry(settings, textvariable=qsm_window_var, width=8).grid(row=0, column=5, padx=(4, 12))
    ttk.Label(settings, text="R2* range").grid(row=0, column=6, sticky="w")
    ttk.Entry(settings, textvariable=r2_min_var, width=8).grid(row=0, column=7, padx=(4, 0))
    ttk.Entry(settings, textvariable=r2_max_var, width=8).grid(row=0, column=8, padx=(4, 8))

    action_frame = ttk.Frame(outer)
    action_frame.grid(row=5, column=0, columnspan=5, sticky="e", pady=(14, 0))
    ttk.Button(action_frame, text="Cancel", command=cancel).pack(side=tk.RIGHT)
    ttk.Button(action_frame, text="Open Viewer", command=run).pack(side=tk.RIGHT, padx=(0, 8))

    outer.columnconfigure(1, weight=1)
    outer.rowconfigure(2, weight=1)
    root.mainloop()
    return result


def open_from_picker(config: dict):
    mode = config["mode"]
    paths = config["paths"]
    vox = config["vox"]
    title = config["title"]

    if mode == "Full QSM suite":
        recon = config.get("recon")
        if recon is None and config.get("infer_recon"):
            recon = infer_recon_base_from_diagnostic_dir(paths[0])
        viewer = QSMDiagnosticViewer(
            paths[0],
            recon_base=recon,
            vox=vox,
            title=title or "QSM diagnostics",
            qsm_window=config["qsm_window"],
        )
    elif mode == "Full QSM suites":
        viewer = None
        for path in paths:
            recon = infer_recon_base_from_diagnostic_dir(path) if config.get("infer_recon") else None
            viewer = QSMDiagnosticViewer(
                path,
                recon_base=recon,
                vox=vox,
                title=f"{title} {input_label(path)}".strip() if title else input_label(path),
                qsm_window=config["qsm_window"],
            )
    elif mode == "R2* compare":
        labels = [input_label(p) for p in paths]
        panels = [load_scalar_panel(path, label, "r2star", config["r2_window"]) for path, label in zip(paths, labels)]
        viewer = MultiMapViewer(panels, vox=vox, title=title or "R2* compare", max_cols=min(4, len(panels)))
    elif mode == "QSM compare":
        labels = [input_label(p) for p in paths]
        half_window = float(config["qsm_window"]) / 2.0
        qsm_limits = (-half_window, half_window)
        panels = [load_scalar_panel(path, label, "qsm", qsm_limits) for path, label in zip(paths, labels)]
        viewer = MultiMapViewer(panels, vox=vox, title=title or "QSM ppm compare", max_cols=min(4, len(panels)))
    elif mode == "R2* + QSM compare":
        labels = [input_label(p) for p in paths]
        half_window = float(config["qsm_window"]) / 2.0
        qsm_limits = (-half_window, half_window)
        panels = []
        for path, label in zip(paths, labels):
            panels.append(load_scalar_panel(path, label, "r2star", config["r2_window"]))
            panels.append(load_scalar_panel(path, label, "qsm", qsm_limits))
        viewer = MultiMapViewer(panels, vox=vox, title=title or "R2* and QSM compare", max_cols=min(4, max(2, len(paths))))
    elif mode == "Generic 2-file compare":
        vol1 = read_cfl(strip_cfl_suffix(paths[0]))
        vol2 = read_cfl(strip_cfl_suffix(paths[1]))
        viewer = CompareViewer(vol1, vol2, vox=vox, title=title or "CFL compare", name1=input_label(paths[0]), name2=input_label(paths[1]))
    else:
        raise ValueError(f"Unknown picker mode: {mode}")
    plt.show()
    return viewer


def main() -> None:
    config = launch_file_picker()
    if config.get("cancelled"):
        return
    open_from_picker(config)


if __name__ == "__main__":
    main()
