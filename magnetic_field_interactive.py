#!/usr/bin/env python3
"""
Magnetic Field Visualization with Tkinter GUI
Displays magnetic field lines for combined current configurations:
- I₁: Current along the z-axis (blue line)
- I₂: Current in a circular wire loop (red ring in xy-plane)

Enter parameters in text fields and click Calculate to generate the plot.
"""

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import numpy as np
from scipy.special import ellipk, ellipe

import matplotlib
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
plt.style.use('dark_background')  # Enable dark mode for plots

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D

import tkinter as tk
from tkinter import ttk

# Physical constants
mu_0 = 4 * np.pi * 1e-7
R = 1.0

# Helper functions
def Bo(i, a):
    if a == 0:
        return 0
    return mu_0 * i / (2 * a)

def al(r, a):
    if a == 0:
        return 0
    return r / a

def be(x, a):
    if a == 0:
        return 0
    return x / a

def ga(x, r):
    return x / r if r != 0 else 0

def Q(r, x, a):
    return (1 + al(r, a))**2 + be(x, a)**2

def k(r, x, a):
    q_val = Q(r, x, a)
    if q_val == 0:
        return 0
    k_squared = 4 * al(r, a) / q_val
    k_squared = np.clip(k_squared, 0, 0.9999999)
    return np.sqrt(k_squared)

def safe_ellipk(m):
    m = np.clip(m, 0, 0.9999999)
    try:
        return ellipk(m)
    except:
        return np.pi / 2 * (1 + m / 4 + 9 * m**2 / 64)

def safe_ellipe(m):
    m = np.clip(m, 0, 0.9999999)
    try:
        return ellipe(m)
    except:
        return np.pi / 2 * (1 - m / 4 - 3 * m**2 / 64)

def B_field_components(s, z, I_ring, I_axis):
    """Calculate magnetic field components at position (s, z)."""
    def B1phi_local(s_local_b1):
        if s_local_b1 < 1e-10:
            return 0
        return (mu_0 * I_ring) / (2 * np.pi * s_local_b1)

    def Bx_loop_local(i_local, a_local, x_local, r_local):
        """Axial component of current loop field."""
        if abs(i_local) < 1e-15:
            return 0
        if r_local < 1e-10:
            if abs(x_local) < 1e-10:
                return Bo(i_local, a_local)
            else:
                denom = (be(x_local, a_local)**2 + 1)**(3/2)
                if abs(denom) < 1e-15:
                    return 0
                return Bo(i_local, a_local) / denom
        else:
            k_val = k(r_local, x_local, a_local)
            k_squared = k_val**2
            q_val = Q(r_local, x_local, a_local)
            denom = q_val - 4 * al(r_local, a_local)
            
            if abs(denom) < 1e-10 or abs(q_val) < 1e-10:
                return 0
            
            E_val = safe_ellipe(k_squared)
            K_val = safe_ellipk(k_squared)
            
            numerator = (1.0 - al(r_local, a_local)**2 - be(x_local, a_local)**2)
            result = Bo(i_local, a_local) * \
                (E_val * (numerator / denom) + K_val) / (np.pi * np.sqrt(q_val))
            
            return result if np.isfinite(result) else 0

    def Br_loop_local(i_local, a_local, x_local, r_local):
        """Radial component of current loop field."""
        if abs(i_local) < 1e-15:
            return 0
        if r_local < 1e-10:
            return 0
        else:
            k_val = k(r_local, x_local, a_local)
            k_squared = k_val**2
            q_val = Q(r_local, x_local, a_local)
            denom = q_val - 4 * al(r_local, a_local)
            
            if abs(denom) < 1e-10 or abs(q_val) < 1e-10:
                return 0
            
            E_val = safe_ellipe(k_squared)
            K_val = safe_ellipk(k_squared)
            
            numerator = (1.0 + al(r_local, a_local)**2 + be(x_local, a_local)**2)
            result = Bo(i_local, a_local) * ga(x_local, r_local) * \
                (E_val * (numerator / denom) - K_val) / (np.pi * np.sqrt(q_val))
            
            return result if np.isfinite(result) else 0

    Bs = Br_loop_local(I_axis, R, z, s)
    Bphi = B1phi_local(s)
    Bz = Bx_loop_local(I_axis, R, z, s)
    
    return (Bs, Bphi, Bz)


def step_euler(s, phi, z, delta, I_ring, I_axis):
    """Euler method: First-order integration step."""
    if s < 1e-10:
        Bs, Bphi, Bz = B_field_components(1e-10, z, I_ring, I_axis)
        if abs(Bz) < 1e-15:
            return (s, phi, z)
        else:
            return (s, phi, z + delta * np.sign(Bz))

    Bs, Bphi_cylindrical, Bz = B_field_components(s, z, I_ring, I_axis)
    B_magnitude = np.sqrt(Bs**2 + Bphi_cylindrical**2 + Bz**2)

    if B_magnitude < 1e-15:
        return (s, phi, z)

    Bs_unit = Bs / B_magnitude
    Bphi_unit_cylindrical = Bphi_cylindrical / B_magnitude
    Bz_unit = Bz / B_magnitude

    s_new = s + delta * Bs_unit
    z_new = z + delta * Bz_unit
    phi_new = phi + (delta * Bphi_unit_cylindrical) / s

    s_new = max(s_new, 1e-10)

    return (s_new, phi_new, z_new)


def step_rk4(s, phi, z, delta, I_ring, I_axis):
    """RK-4 method: Fourth-order Runge-Kutta integration step."""
    if s < 1e-10:
        s = 1e-10
    
    # Helper function to compute derivatives
    def derivatives(s_val, phi_val, z_val):
        Bs, Bphi, Bz = B_field_components(s_val, z_val, I_ring, I_axis)
        B_magnitude = np.sqrt(Bs**2 + Bphi**2 + Bz**2)
        
        if B_magnitude < 1e-15:
            return (0, 0, 0)
        
        ds_dt = Bs / B_magnitude
        dz_dt = Bz / B_magnitude
        dphi_dt = (Bphi / B_magnitude) / s_val if s_val > 1e-10 else 0
        
        return (ds_dt, dphi_dt, dz_dt)
    
    # k1
    k1_s, k1_phi, k1_z = derivatives(s, phi, z)
    
    # k2
    s2 = s + 0.5 * delta * k1_s
    phi2 = phi + 0.5 * delta * k1_phi
    z2 = z + 0.5 * delta * k1_z
    k2_s, k2_phi, k2_z = derivatives(s2, phi2, z2)
    
    # k3
    s3 = s + 0.5 * delta * k2_s
    phi3 = phi + 0.5 * delta * k2_phi
    z3 = z + 0.5 * delta * k2_z
    k3_s, k3_phi, k3_z = derivatives(s3, phi3, z3)
    
    # k4
    s4 = s + delta * k3_s
    phi4 = phi + delta * k3_phi
    z4 = z + delta * k3_z
    k4_s, k4_phi, k4_z = derivatives(s4, phi4, z4)
    
    # Combine
    s_new = s + (delta / 6.0) * (k1_s + 2*k2_s + 2*k3_s + k4_s)
    phi_new = phi + (delta / 6.0) * (k1_phi + 2*k2_phi + 2*k3_phi + k4_phi)
    z_new = z + (delta / 6.0) * (k1_z + 2*k2_z + 2*k3_z + k4_z)
    
    s_new = max(s_new, 1e-10)
    
    return (s_new, phi_new, z_new)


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
        
        # Configure root for dark mode
        self.root.configure(bg=self.bg_color)
        
        # Create main container
        main_frame = tk.Frame(root, bg=self.bg_color)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel for controls
        control_frame = tk.Frame(main_frame, width=250, relief=tk.RIDGE, bd=2, bg=self.bg_color)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        control_frame.pack_propagate(False)
        
        # Title
        title_label = tk.Label(control_frame, text="Parameters", 
                              font=('Arial', 16, 'bold'), bg=self.bg_color, fg=self.fg_color)
        title_label.pack(pady=(10, 20))
        
        # Parameter entries
        self.entries = {}
        
        parameters = [
            ('s (radius)', 's', '0.80'),
            ('φ (angle)', 'phi', '5.5'),
            ('z (height)', 'z', '0.0'),
            ('log₁₀(δ)', 'delta_exp', '-2.6'),
            ('log₁₀(steps)', 'steps_exp', '3.98'),
            ('I₁ (axis)', 'I1', '0'),
            ('I₂ (ring)', 'I2', '1')
        ]
        
        for label, key, default in parameters:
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
        
        # Solver method dropdown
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
        
        # Calculate button
        calc_button = tk.Button(control_frame, text="Calculate", 
                               font=('Arial', 14, 'bold'),
                               bg='#4CAF50', fg='white',
                               command=self.calculate_plot,
                               cursor='hand2', relief=tk.RAISED,
                               bd=3, padx=30, pady=12)
        calc_button.pack(pady=30)
        
        # Status label
        self.status_label = tk.Label(control_frame, text="Ready", 
                                    font=('Arial', 10),
                                    fg=self.fg_color, bg=self.bg_color, wraplength=230)
        self.status_label.pack(pady=(0, 15))
        
        # Instructions
        instructions = (
            "Parameters:\n"
            "s: starting point, radial coordinate\n"
            "phi: starting point, azimuthal coordinate\n"
            "z: starting point, vertical coordinate\n"
            "delta: universal integration step length (log scale)\n"
            "steps: total number of integration steps (log scale)\n\n"
            "Solver Methods:\n"
            "   • Euler (faster, less accurate)\n"
            "   • 4th Order Runge-Kutta [RK-4](slower, more accurate)\n\n"
            "Drag plot to rotate view.\n\n"
        )
        instr_label = tk.Label(control_frame, text=instructions,
                              font=('Arial', 9), justify=tk.LEFT,
                              wraplength=230, bg=self.bg_color, fg=self.fg_color)
        instr_label.pack(pady=(10, 0), padx=10)
        
        # Right panel for plot
        plot_frame = tk.Frame(main_frame, relief=tk.SUNKEN, bd=2, bg=self.bg_color)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Create matplotlib figure - use Figure instead of plt.figure
        self.fig = Figure(figsize=(10, 8), dpi=100, facecolor='#1a1a1a')
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_facecolor('#1a1a1a')
        
        # Embed matplotlib in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initial plot
        self.root.after(100, self.calculate_plot)
    
    def update_status(self, message, color='white'):
        """Update status label."""
        self.status_label.config(text=message, fg=color)
        self.root.update_idletasks()
    
    def calculate_plot(self):
        """Calculate and display the plot."""
        try:
            self.update_status("Calculating...", 'orange')
            
            # Get values
            s_start = float(self.entries['s'].get())
            phi_start = float(self.entries['phi'].get())
            z_start = float(self.entries['z'].get())
            delta_exp = float(self.entries['delta_exp'].get())
            steps_exp = float(self.entries['steps_exp'].get())
            I1_val = float(self.entries['I1'].get())
            I2_val = float(self.entries['I2'].get())
            
            delta_step = 10**delta_exp
            num_steps = int(min(10**steps_exp, 100000))
            
            # Clear plot
            self.ax.clear()
            self.ax.set_facecolor('#1a1a1a')
            
            # Draw z-axis current (I1)
            self.ax.quiver(0, 0, -1, 0, 0, 2, color='blue', 
                          linewidth=2.5, arrow_length_ratio=0.15, alpha=0.8)
            self.ax.plot([0, 0], [0, 0], [-2, 2], color='blue', 
                        linewidth=2.5, label='I₁ (axis)', alpha=0.8)
            
            # Draw wire ring (I2)
            plot_phi_ring = np.linspace(0, 2 * np.pi, 100)
            x_ring = R * np.cos(plot_phi_ring)
            y_ring = R * np.sin(plot_phi_ring)
            z_ring = np.zeros_like(plot_phi_ring)
            
            self.ax.plot(x_ring, y_ring, z_ring, color='red', 
                        linewidth=2.5, label='I₂ (ring)', alpha=0.8)
            
            # Add arrows
            num_arrows = 4
            arrow_indices = np.linspace(0, len(plot_phi_ring) - 1, num_arrows, dtype=int)
            
            for i in arrow_indices:
                x_arrow = x_ring[i]
                y_arrow = y_ring[i]
                z_arrow = z_ring[i]
                
                if i < len(plot_phi_ring) - 1:
                    dx = x_ring[i+1] - x_ring[i]
                    dy = y_ring[i+1] - y_ring[i]
                else:
                    dx = x_ring[1] - x_ring[0]
                    dy = y_ring[1] - y_ring[0]
                
                arrow_length = np.sqrt(dx**2 + dy**2)
                if arrow_length > 0:
                    dx_norm = dx / arrow_length
                    dy_norm = dy / arrow_length
                    
                    self.ax.quiver(x_arrow, y_arrow, z_arrow, dx_norm, dy_norm, 0, 
                                 length=0.5, color='red', arrow_length_ratio=0.5, alpha=0.8)
            
            # Trace field line
            current_s, current_phi, current_z = s_start, phi_start, z_start
            field_line_s = [current_s]
            field_line_phi = [current_phi]
            field_line_z = [current_z]
            
            # Select solver method
            solver_method = self.solver_var.get()
            if solver_method == "RK-4":
                step_function = step_rk4
            else:
                step_function = step_euler
            
            for step in range(num_steps):
                current_s, current_phi, current_z = step_function(
                    current_s, current_phi, current_z, delta_step, I1_val, I2_val)
                field_line_s.append(current_s)
                field_line_phi.append(current_phi)
                field_line_z.append(current_z)
                
                if abs(current_z) > 5 or current_s > 5:
                    break
            
            # Convert to Cartesian
            field_line_x = [s * np.cos(phi) for s, phi in zip(field_line_s, field_line_phi)]
            field_line_y = [s * np.sin(phi) for s, phi in zip(field_line_s, field_line_phi)]
            
            # Plot field line
            self.ax.plot(field_line_x, field_line_y, field_line_z, 
                        color='green', linewidth=2.5, label='Field Line', alpha=0.9)
            
            # Formatting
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
            
            # Draw canvas
            self.canvas.draw()
            
            self.update_status(f"Complete! ({len(field_line_s)} points, {solver_method})", 'green')
            
        except ValueError as e:
            self.update_status(f"Error: Invalid input", 'red')
        except Exception as e:
            self.update_status(f"Error: {str(e)}", 'red')
            print(f"Error details: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    print("Starting Magnetic Field Visualizer...")
    root = tk.Tk()
    app = MagneticFieldApp(root)
    print("GUI Ready!")
    root.mainloop()