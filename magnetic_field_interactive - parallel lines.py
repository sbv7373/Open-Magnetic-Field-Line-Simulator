#!/usr/bin/env python3
"""
Magnetic Field Visualization with Tkinter GUI
Modified: Two parallel vertical currents (no loop)

- Wire 1 at x = -0.5
- Wire 2 at x = +0.5
"""

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import numpy as np

import matplotlib
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
plt.style.use('dark_background')

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import tkinter as tk
from tkinter import ttk

# Physical constant
mu_0 = 4 * np.pi * 1e-7


def B_field_components(x, y, z, I1, I2):
    """
    Magnetic field from two vertical wires at x = ±0.5 (Cartesian).
    """

    def wire_field(x, y, x0, y0, I):
        dx = x - x0
        dy = y - y0
        r2 = dx**2 + dy**2

        if r2 < 1e-12:
            return (0.0, 0.0, 0.0)

        factor = mu_0 * I / (2 * np.pi * r2)
        Bx = -factor * dy
        By =  factor * dx
        Bz = 0.0
        return (Bx, By, Bz)

    Bx1, By1, Bz1 = wire_field(x, y, -0.5, 0.0, I1)
    Bx2, By2, Bz2 = wire_field(x, y,  0.5, 0.0, I2)

    return (Bx1 + Bx2, By1 + By2, Bz1 + Bz2)


def step_euler(x, y, z, delta, I1, I2):
    Bx, By, Bz = B_field_components(x, y, z, I1, I2)

    B_mag = np.sqrt(Bx**2 + By**2 + Bz**2)
    if B_mag < 1e-15:
        return (x, y, z)

    x_new = x + delta * (Bx / B_mag)
    y_new = y + delta * (By / B_mag)
    z_new = z + delta * (Bz / B_mag)

    return (x_new, y_new, z_new)


def step_rk4(x, y, z, delta, I1, I2):

    def derivatives(x_val, y_val, z_val):
        Bx, By, Bz = B_field_components(x_val, y_val, z_val, I1, I2)
        B_mag = np.sqrt(Bx**2 + By**2 + Bz**2)

        if B_mag < 1e-15:
            return (0.0, 0.0, 0.0)

        return (Bx / B_mag, By / B_mag, Bz / B_mag)

    k1x, k1y, k1z = derivatives(x, y, z)
    k2x, k2y, k2z = derivatives(
        x + 0.5 * delta * k1x,
        y + 0.5 * delta * k1y,
        z + 0.5 * delta * k1z
    )
    k3x, k3y, k3z = derivatives(
        x + 0.5 * delta * k2x,
        y + 0.5 * delta * k2y,
        z + 0.5 * delta * k2z
    )
    k4x, k4y, k4z = derivatives(
        x + delta * k3x,
        y + delta * k3y,
        z + delta * k3z
    )

    x_new = x + (delta / 6.0) * (k1x + 2*k2x + 2*k3x + k4x)
    y_new = y + (delta / 6.0) * (k1y + 2*k2y + 2*k3y + k4y)
    z_new = z + (delta / 6.0) * (k1z + 2*k2z + 2*k3z + k4z)

    return (x_new, y_new, z_new)

    k3 = derivatives(
        s + 0.5 * delta * k2[0],
        phi + 0.5 * delta * k2[1],
        z + 0.5 * delta * k2[2]
    )

    k4 = derivatives(
        s + delta * k3[0],
        phi + delta * k3[1],
        z + delta * k3[2]
    )

    s_new = s + (delta/6)*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
    phi_new = phi + (delta/6)*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
    z_new = z + (delta/6)*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2])

    return (max(s_new, 1e-10), phi_new, z_new)

class MagneticFieldApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Magnetic Field Visualization")
        self.root.geometry("1400x800")

        # Dark mode colors
        self.bg_color = '#2b2b2b'
        self.fg_color = '#ffffff'
        self.entry_bg = '#404040'
        self.button_bg = '#555555'
        self.button_fg = '#ffffff'

        # Configure ttk styles for dark mode
        style = ttk.Style()
        style.configure('TCombobox', fieldbackground=self.entry_bg, background=self.entry_bg,
                        foreground=self.fg_color, selectbackground=self.button_bg,
                        selectforeground=self.fg_color)

        self.root.configure(bg=self.bg_color)

        main_frame = tk.Frame(root, bg=self.bg_color)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Left panel for controls
        control_frame = tk.Frame(main_frame, width=250, relief=tk.RIDGE, bd=2, bg=self.bg_color)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        control_frame.pack_propagate(False)

        title_label = tk.Label(control_frame, text="Parameters",
                               font=('Arial', 16, 'bold'), bg=self.bg_color, fg=self.fg_color)
        title_label.pack(pady=(10, 20))

        self.entries = {}

        params = [
            ('n lines', 'n_lines', '20'),
            ('z (start)', 'z', '0.0'),
            ('log₁₀(δ)', 'delta_exp', '-2.6'),
            ('log₁₀(steps)', 'steps_exp', '3.98'),
            ('I₁', 'I1', '1'),
            ('I₂', 'I2', '1')
        ]

        for label, key, default in params:
            frame = tk.Frame(control_frame, bg=self.bg_color)
            frame.pack(fill=tk.X, pady=8, padx=10)

            lbl = tk.Label(frame, text=label, font=('Arial', 14), anchor='w', width=15,
                           bg=self.bg_color, fg=self.fg_color)
            lbl.pack(side=tk.LEFT)

            entry = tk.Entry(frame, font=('Arial', 14), width=10, justify='right',
                             bg=self.entry_bg, fg=self.fg_color, insertbackground=self.fg_color)
            entry.insert(0, default)
            entry.pack(side=tk.RIGHT)
            self.entries[key] = entry

        solver_frame = tk.Frame(control_frame, bg=self.bg_color)
        solver_frame.pack(fill=tk.X, pady=12, padx=10)

        solver_label = tk.Label(solver_frame, text="Solver Method",
                                font=('Arial', 11), anchor='w', width=15,
                                bg=self.bg_color, fg=self.fg_color)
        solver_label.pack(side=tk.LEFT)

        self.solver_var = tk.StringVar(value="Euler")
        solver_dropdown = ttk.Combobox(solver_frame, textvariable=self.solver_var,
                                       values=["Euler", "RK-4"],
                                       state='readonly', width=8, font=('Arial', 10))
        solver_dropdown.pack(side=tk.RIGHT)
        solver_dropdown.current(0)

        calc_button = tk.Button(control_frame, text="Calculate",
                                font=('Arial', 14, 'bold'),
                                bg='#4CAF50', fg='white',
                                command=self.calculate_plot,
                                cursor='hand2', relief=tk.RAISED,
                                bd=3, padx=30, pady=12)
        calc_button.pack(pady=30)

        self.status_label = tk.Label(control_frame, text="Ready",
                                     font=('Arial', 10),
                                     fg=self.fg_color, bg=self.bg_color, wraplength=230)
        self.status_label.pack(pady=(0, 15))

        instructions = (
            "Parameters:\n"
            "n lines: number of streamlines to trace\n"
            "z: start height for all lines\n"
            "delta: universal integration step length (log scale)\n"
            "steps: total number of integration steps (log scale)\n\n"
            "Solver Methods:\n"
            "   • Euler (faster, less accurate)\n"
            "   • 4th Order Runge-Kutta [RK-4] (slower, more accurate)\n\n"
            "All lines are rendered in green.\n\n"
        )
        instr_label = tk.Label(control_frame, text=instructions,
                               font=('Arial', 9), justify=tk.LEFT,
                               wraplength=230, bg=self.bg_color, fg=self.fg_color)
        instr_label.pack(pady=(10, 0), padx=10)

        plot_frame = tk.Frame(main_frame, relief=tk.SUNKEN, bd=2, bg=self.bg_color)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(10, 8), dpi=100, facecolor='#1a1a1a')
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_facecolor('#1a1a1a')

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.root.after(100, self.calculate_plot)

    def update_status(self, message, color='white'):
        self.status_label.config(text=message, fg=color)
        self.root.update_idletasks()

    def calculate_plot(self):
        try:
            self.update_status("Calculating...", 'orange')

            n_lines = int(self.entries['n_lines'].get())
            z_start = float(self.entries['z'].get())
            delta_exp = float(self.entries['delta_exp'].get())
            steps_exp = float(self.entries['steps_exp'].get())
            I1_val = float(self.entries['I1'].get())
            I2_val = float(self.entries['I2'].get())

            delta_step = 10**delta_exp
            num_steps = int(min(10**steps_exp, 100000))

            self.ax.clear()
            self.ax.set_facecolor('#1a1a1a')

            self.ax.quiver(-0.5, 0, -2, 0, 0, 4, color='blue', linewidth=2.5,
                           arrow_length_ratio=0.15, alpha=0.8)
            self.ax.plot([-0.5, -0.5], [0, 0], [-2, 2], color='blue',
                         linewidth=2.5, label='I₁', alpha=0.8)

            self.ax.quiver(0.5, 0, -2, 0, 0, 4, color='red', linewidth=2.5,
                           arrow_length_ratio=0.15, alpha=0.8)
            self.ax.plot([0.5, 0.5], [0, 0], [-2, 2], color='red',
                         linewidth=2.5, label='I₂', alpha=0.8)

            solver_method = self.solver_var.get()
            step_function = step_rk4 if solver_method == 'RK-4' else step_euler

            start_radius = 0.5
            center_x, center_y = 0.0, 0.0

            for i in range(n_lines):
                theta0 = 2*np.pi*i / n_lines
                current_x = center_x + start_radius * np.cos(theta0)
                current_y = center_y + start_radius * np.sin(theta0)
                current_z = z_start

                path_x = [current_x]
                path_y = [current_y]
                path_z = [current_z]

                for step in range(num_steps):
                    current_x, current_y, current_z = step_function(
                        current_x, current_y, current_z, delta_step, I1_val, I2_val)
                    path_x.append(current_x)
                    path_y.append(current_y)
                    path_z.append(current_z)

                    if abs(current_z) > 5 or abs(current_x) > 5 or abs(current_y) > 5:
                        break

                line_label = 'Field Lines' if i == 0 else None
                self.ax.plot(path_x, path_y, path_z,
                             color='green', linewidth=1.5, alpha=0.9, label=line_label)

            self.ax.set_xlabel("x", fontsize=12, fontweight='bold')
            self.ax.set_ylabel("y", fontsize=12, fontweight='bold')
            self.ax.set_zlabel("z", fontsize=12, fontweight='bold')
            self.ax.set_title(f'Magnetic Field Lines ({solver_method} Method)',
                              fontsize=14, fontweight='bold')
            self.ax.view_init(elev=30, azim=45)
            self.ax.grid(True, alpha=0.3)

            max_range = 2.0
            self.ax.set_xlim(-max_range/2, max_range/2)
            self.ax.set_ylim(-max_range/2, max_range/2)
            self.ax.set_zlim(-max_range/2, max_range/2)

            self.ax.legend(loc='upper right', fontsize=10)
            self.canvas.draw()

            self.update_status(f"Complete! ({n_lines} lines, {solver_method})", 'green')

        except ValueError:
            self.update_status("Error: Invalid input", 'red')
        except Exception as e:
            self.update_status(f"Error: {str(e)}", 'red')
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    print("Starting Magnetic Field Visualizer...")
    root = tk.Tk()
    app = MagneticFieldApp(root)
    print("GUI Ready!")
    root.mainloop()