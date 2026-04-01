import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# 1. CARGA DE DATOS
df_imu = pd.read_csv('tello_imu_example.csv', sep=',')
time = df_imu['time_s'].values
gyro = df_imu[['gyro_p_rad_s', 'gyro_q_rad_s', 'gyro_r_rad_s']].values
accel = df_imu[['accel_x_m_s2', 'accel_y_m_s2', 'accel_z_m_s2']].values
dt = time[1] - time[0]

# 2. PROCESAMIENTO CON CUATERNIÓN DIRECTO
# Estado inicial
q_lab = np.array([1.0, 0.0, 0.0, 0.0]) # q_w, q_x, q_y, q_z
v = np.array([5.0, 0.0, 0.0])          # Velocidad inicial
p_xyz = np.array([0.0, 0.0, 0.0])      # Posición inicial

euler_angles, pos = [], []
quat_history = []

# Calibración de Bias
bias_accel = np.mean(accel[0:20], axis=0) + np.array([0, 0, 9.81])

for i in range(len(time)):
    p, q, r = gyro[i]
    
    # A. EVOLUCIÓN DEL CUATERNIÓN (Sin Matriz H) 
    # dq = 0.5 * q * omega
    dq = 0.5 * np.array([
        -q_lab[1]*p - q_lab[2]*q - q_lab[3]*r,
         q_lab[0]*p + q_lab[2]*r - q_lab[3]*q,
         q_lab[0]*q - q_lab[1]*r + q_lab[3]*p,
         q_lab[0]*r + q_lab[1]*q - q_lab[2]*p
    ])
    
    q_lab += dq * dt
    q_lab /= np.linalg.norm(q_lab) # Normalización unitaria
    quat_history.append(q_lab.copy())

    # --- B. EXTRACCIÓN DE ÁNGULOS DE EULER (Para visualización) ---
    phi = np.arctan2(2*(q_lab[0]*q_lab[1] + q_lab[2]*q_lab[3]), 1 - 2*(q_lab[1]**2 + q_lab[2]**2))
    theta = np.arcsin(np.clip(2*(q_lab[0]*q_lab[2] - q_lab[3]*q_lab[1]), -1.0, 1.0))
    psi = np.arctan2(2*(q_lab[0]*q_lab[3] + q_lab[1]*q_lab[2]), 1 - 2*(q_lab[2]**2 + q_lab[3]**2))
    euler_angles.append([phi, theta, psi])

    # C. NAVEGACIÓN (psi = 0) 
    psi_nav = 0.0 
    
    # Reconstrucción de matrices para C_b/v
    Rx_nav = np.array([[1, 0, 0], [0, np.cos(phi), np.sin(phi)], [0, -np.sin(phi), np.cos(phi)]])
    Ry_nav = np.array([[np.cos(theta), 0, -np.sin(theta)], [0, 1, 0], [np.sin(theta), 0, np.cos(theta)]])
    Rz_nav = np.array([[np.cos(psi_nav), np.sin(psi_nav), 0], [-np.sin(psi_nav), np.cos(psi_nav), 0], [0, 0, 1]])
    
    C_bv = Rx_nav @ Ry_nav @ Rz_nav 
    C_vb = C_bv.T # Transpose
    
    # Aceleración en NED y Doble Integración 1/s
    a_ned = C_vb @ (accel[i] - bias_accel) + np.array([0, 0, 9.81]) 
    v += a_ned * dt
    p_xyz += v * dt
    pos.append(p_xyz.copy())

euler_angles = np.array(euler_angles)
pos = np.array(pos)

# 3. DISEÑO DE DRON 
def draw_drone(ax, R, offset=np.zeros(3), scale=1.0):
    w, l, h = 0.2*scale, 0.3*scale, 0.1*scale
    v_body = np.array([[-l,-w,0],[l,-w,0],[l,w,0],[-l,w,0],[-l,-w,-h],[l,-w,-h],[l,w,-h],[-l,w,-h]])
    v_rot = (R @ v_body.T).T + offset
    faces = [[v_rot[0],v_rot[1],v_rot[2],v_rot[3]], [v_rot[4],v_rot[5],v_rot[6],v_rot[7]],
             [v_rot[0],v_rot[1],v_rot[5],v_rot[4]], [v_rot[2],v_rot[3],v_rot[7],v_rot[6]],
             [v_rot[0],v_rot[3],v_rot[7],v_rot[4]], [v_rot[1],v_rot[2],v_rot[6],v_rot[5]]]
    ax.add_collection3d(Poly3DCollection(faces, facecolors='cyan', edgecolors='blue', alpha=0.8))

    arm_len, prop_r = 0.5 * scale, 0.15 * scale
    m_pos = np.array([[arm_len, arm_len, 0], [arm_len, -arm_len, 0], [-arm_len, arm_len, 0], [-arm_len, -arm_len, 0]])
    for i in range(4):
        arm_line = (R @ np.array([[0,0,0], m_pos[i]]).T).T + offset
        ax.plot(arm_line[:,0], arm_line[:,1], arm_line[:,2], 'k-', lw=1.5)
        p_temp = np.array([[prop_r,prop_r,0], [-prop_r,-prop_r,0], [prop_r,-prop_r,0], [-prop_r,prop_r,0]])
        p_rot = (R @ (p_temp + m_pos[i]).T).T + offset
        color = 'red' if m_pos[i, 0] > 0 else 'green'
        ax.plot(p_rot[:2,0], p_rot[:2,1], p_rot[:2,2], color, lw=1.5)
        ax.plot(p_rot[2:,0], p_rot[2:,1], p_rot[2:,2], color, lw=1.5)

# Configuración de límites
max_range = np.array([pos[:,0].max()-pos[:,0].min(), pos[:,1].max()-pos[:,1].min(), pos[:,2].max()-pos[:,2].min()]).max() / 2.0
mid_x, mid_y, mid_z = np.mean(pos, axis=0)

fig = plt.figure(figsize=(16, 10))
ax_traj = fig.add_subplot(121, projection='3d') 
ax_drone = fig.add_subplot(322, projection='3d') 
ax_euler = fig.add_subplot(324)                  
ax_pqr = fig.add_subplot(326)                    

def update(frame):
    for ax in [ax_traj, ax_drone, ax_euler, ax_pqr]: ax.cla()
    
    p_ang, t_ang, s_ang = euler_angles[frame]
    Rx = np.array([[1,0,0],[0,np.cos(p_ang),-np.sin(p_ang)],[0,np.sin(p_ang),np.cos(p_ang)]])
    Ry = np.array([[np.cos(t_ang),0,np.sin(t_ang)],[0,1,0],[-np.sin(t_ang),0,np.cos(t_ang)]])
    Rz = np.array([[np.cos(s_ang),-np.sin(s_ang),0],[np.sin(s_ang),np.cos(s_ang),0],[0,0,1]])
    R_full = Rz @ Ry @ Rx

    # Trayectoria 3D (Z invertido para que Altitud sea arriba)
    ax_traj.plot(pos[:frame, 0], pos[:frame, 1], pos[:frame, 2], 'b', alpha=0.6, lw=2) 
    draw_drone(ax_traj, R_full, offset=pos[frame], scale=0.8) 
    ax_traj.set_xlim(mid_x - max_range, mid_x + max_range)
    ax_traj.set_ylim(mid_y - max_range, mid_y + max_range)
    ax_traj.set_zlim(mid_z + max_range, mid_z - max_range) 
    ax_traj.set_title(f"Trayectoria NED (Tiempo: {time[frame]:.1f}s)")

    # Visor de Actitud
    draw_drone(ax_drone, R_full, scale=1.5)
    ax_drone.set_xlim([-2, 2]); ax_drone.set_ylim([-2, 2]); ax_drone.set_zlim([2, -2]) 
    ax_drone.set_title("Visor de Actitud")

    # Gráficas Euler y PQR 
    ax_euler.plot(time[:frame], np.degrees(euler_angles[:frame, 0]), 'r', label='Roll')
    ax_euler.plot(time[:frame], np.degrees(euler_angles[:frame, 1]), 'g', label='Pitch')
    ax_euler.plot(time[:frame], np.degrees(euler_angles[:frame, 2]), 'b', label='Yaw')
    ax_euler.legend(loc='upper right'); ax_euler.grid(True)

    ax_pqr.plot(time[:frame], gyro[:frame, 0], 'r', label='p')
    ax_pqr.plot(time[:frame], gyro[:frame, 1], 'g', label='q')
    ax_pqr.plot(time[:frame], gyro[:frame, 2], 'b', label='r')
    ax_pqr.legend(loc='upper right'); ax_pqr.grid(True)

ani = FuncAnimation(fig, update, frames=range(0, len(time), 15), interval=30, repeat=False)
plt.tight_layout()
plt.show()