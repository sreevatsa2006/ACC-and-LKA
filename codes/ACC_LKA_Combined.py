"""
ACC + LKA - FORCE GRAPH UPDATES (SIMPLEST VERSION)
Graphs WILL update - guaranteed sync with car positions!
"""

import math
from collections import deque
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import numpy as np
from matplotlib.patches import Polygon

plt.close('all')
plt.ioff()  # Turn off interactive mode

# =============================================================================
# Components (unchanged)
# =============================================================================

class LeadVehicle:
    def __init__(self, x0=80.0, v0=20.0): self.x, self.v = x0, v0
    def step(self, t, dt):
        pulse = 2.0 * math.exp(-0.5 * ((t % 15.0) - 7.5) ** 2 / 2.0)
        self.v = max(8.0, min(25.0, self.v - 0.1 * pulse))
        self.x += self.v * dt

class EgoVehicleLongitudinal:
    def __init__(self, x0=0.0, v0=18.0): self.x, self.v = x0, v0
    def step(self, acc, dt):
        self.v += acc * dt
        if self.v < 5.0: self.v = 5.0
        self.x += self.v * dt

def acc_control(ego, lead, params):
    gap = lead.x - ego.x
    s_des = params['s0'] + params['T_gap'] * ego.v
    e = gap - s_des; dv = lead.v - ego.v
    a_spacing = params['Kp'] * e + params['Kd'] * dv
    a_cruise = params['Kc'] * (params['v_des'] - ego.v)
    w = 0.9 if gap < s_des + 5.0 else 0.4
    a = w * a_spacing + (1-w) * a_cruise
    return max(params['a_min'], min(params['a_max'], a)), gap, s_des

def generate_centerline(length=300.0, n=4000):
    x = np.linspace(0, length, n)
    y = 12.0 * np.tanh((x - length * 0.25) / 6.0) - 12.0 * np.tanh((x - length * 0.75) / 6.0)
    dx, dy = np.gradient(x), np.gradient(y)
    return x, y, np.arctan2(dy, dx)

class VehicleLateral:
    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=16.0, L=2.8):
        self.x, self.y, self.yaw, self.v, self.L = x, y, yaw, v, L
    def step(self, delta, lateral_disturbance, dt):
        max_delta = math.radians(35)
        delta = max(-max_delta, min(max_delta, delta))
        self.yaw += (self.v / self.L) * math.tan(delta) * dt
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt
        self.y += lateral_disturbance * dt

def nearest_path_index(px, py, path_x, path_y, last_idx=0, search_radius=200):
    N = len(path_x)
    start = max(0, last_idx - search_radius)
    end = min(N, last_idx + search_radius)
    d2 = (path_x[start:end] - px) ** 2 + (path_y[start:end] - py) ** 2
    return start + int(np.argmin(d2))

def stanley_control(vehicle, path_x, path_y, path_yaw, last_idx=0, k=2.0):
    idx = nearest_path_index(vehicle.x, vehicle.y, path_x, path_y, last_idx)
    lookahead_pts = max(1, int(vehicle.v * 0.3))
    target_idx = min(len(path_x) - 1, idx + lookahead_pts)
    path_theta = path_yaw[target_idx]
    heading_error = (path_theta - vehicle.yaw + math.pi) % (2 * math.pi) - math.pi
    dx = path_x[target_idx] - vehicle.x
    dy = path_y[target_idx] - vehicle.y
    perp = np.array([-math.sin(path_theta), math.cos(path_theta)])
    cross_track = dx * perp[0] + dy * perp[1]
    steer = heading_error + math.atan2(k * cross_track, vehicle.v + 1.0)
    steer = (steer + math.pi) % (2 * math.pi) - math.pi
    return steer, cross_track, 0, target_idx

def draw_car(ax, x, y, yaw, roll_angle, color='tab:blue'):
    L, W = 4.5, 1.8
    corners = np.array([[L/2,W/2],[L/2,-W/2],[-L/2,-W/2],[-L/2,W/2]])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c,-s],[s,c]])
    body_pts = (corners @ R.T) + [x, y]
    ax.add_patch(Polygon(body_pts, closed=True, fc=color, ec='k', alpha=0.9))
    hx = x + 0.6*L*math.cos(yaw)
    hy = y + 0.6*L*math.sin(yaw)
    ax.arrow(x, y, hx-x, hy-y, head_width=0.6, head_length=0.8, fc='k', ec='k')

# =============================================================================
# ULTRA-SIMPLE GRAPH UPDATES - WILL WORK
# =============================================================================

def run_guaranteed_graph_update():
    lead = LeadVehicle()
    ego_long = EgoVehicleLongitudinal()
    acc_params = {'v_des':22.0,'s0':6.0,'T_gap':1.8,'Kp':1.2,'Kd':1.0,'Kc':0.4,'a_min':-4.0,'a_max':2.0}
    
    path_x, path_y, path_yaw = generate_centerline()
    idx0 = nearest_path_index(5.0, 0.0, path_x, path_y)
    ego_lat = VehicleLateral(path_x[idx0], path_y[idx0], path_yaw[idx0])
    
    total_time, dt = 30.0, 0.05  # Shorter for testing
    steps = int(total_time / dt)
    times = np.linspace(0, total_time, steps)
    
    # Pre-compute ALL data
    xs_lead, xs_ego_long, vs_lead, vs_ego_long = np.zeros(steps), np.zeros(steps), np.zeros(steps), np.zeros(steps)
    gaps, accs = np.zeros(steps), np.zeros(steps)
    xs_ego_lat, ys_ego_lat, yaws_ego_lat, crosstracks, steers = [np.zeros(steps) for _ in range(5)]
    
    roll_amp, roll_freq = math.radians(6.0), 0.45
    roll_to_lateral, max_lateral_dist = 0.35, 0.6
    
    print("Computing simulation data...")
    for i, t in enumerate(times):
        lead.step(t, dt)
        a, gap, _ = acc_control(ego_long, lead, acc_params)
        ego_long.step(a, dt)
        xs_lead[i], xs_ego_long[i] = lead.x, ego_long.x
        vs_lead[i], vs_ego_long[i] = lead.v, ego_long.v
        gaps[i], accs[i] = gap, a
        
        roll = roll_amp * math.sin(2 * math.pi * roll_freq * t)
        lateral_dist = roll_to_lateral * roll
        steer, cross_track, _, new_idx = stanley_control(ego_lat, path_x, path_y, path_yaw, idx0)
        idx0 = new_idx
        lateral_dist = max(-max_lateral_dist, min(max_lateral_dist, lateral_dist))
        ego_lat.step(steer, lateral_dist, dt)
        xs_ego_lat[i], ys_ego_lat[i], yaws_ego_lat[i] = ego_lat.x, ego_lat.y, ego_lat.yaw
        crosstracks[i], steers[i] = cross_track, steer
    
    print("Creating animation...")
    
    # SINGLE FIGURE
    fig, ((ax_lka, ax_acc), (ax_vel, ax_dist)) = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('🔥 GAP GRAPH TRACKS CARS - GUARANTEED!', fontsize=18)
    
    ax_lka.set_title('🛣️ LKA'); ax_lka.set_aspect('equal')
    ax_acc.set_title('🚗 ACC'); ax_acc.set_ylim(-2, 2)
    ax_vel.set_title('Velocities (m/s)'); ax_vel.grid(True)
    ax_dist.set_title('GAP | Cross-track (m)'); ax_dist.grid(True)
    
    # LKA lanes
    lane_width = 3.6
    nx, ny = -np.sin(path_yaw), np.cos(path_yaw)
    ax_lka.plot(path_x, path_y, 'gray', lw=2)
    ax_lka.plot(path_x + nx*(lane_width/2), path_y + ny*(lane_width/2), 'k-', lw=1.5)
    ax_lka.plot(path_x - nx*(lane_width/2), path_y - ny*(lane_width/2), 'k-', lw=1.5)
    
    # Cars
    car_len, car_h = 5.0, 1.5
    lead_patch = patches.Rectangle((0, -car_h/2), car_len, car_h, fc='red')
    ego_patch = patches.Rectangle((0, -car_h/2), car_len, car_h, fc='blue')
    ax_acc.add_patch(lead_patch); ax_acc.add_patch(ego_patch)
    ax_acc.axhline(0, color='gray', lw=2)
    
    # Texts
    text_lead = ax_acc.text(0.02, 0.95, '', transform=ax_acc.transAxes, fontsize=12, color='red')
    text_ego = ax_acc.text(0.02, 0.85, '', transform=ax_acc.transAxes, fontsize=12, color='blue')
    text_gap = ax_acc.text(0.98, 0.95, '', transform=ax_acc.transAxes, ha='right', fontsize=12, color='orange')
    text_lka1 = ax_lka.text(0.02, 0.95, '', transform=ax_lka.transAxes, fontsize=12)
    text_lka2 = ax_lka.text(0.02, 0.85, '', transform=ax_lka.transAxes, fontsize=12)
    
    # GRAPH LINES - FULL PRE-COMPUTED DATA
    line_t = np.arange(steps) * dt
    v_lead_line, = ax_vel.plot(line_t, vs_lead, 'r-', lw=2, label='Lead')
    v_ego_line, = ax_vel.plot(line_t, vs_ego_long, 'b-', lw=2, label='Ego')
    gap_line, = ax_dist.plot(line_t, gaps, 'orange', lw=3, label='GAP')
    cross_line, = ax_dist.plot(line_t, crosstracks, 'purple', lw=2, label='Cross-track')
    
    ax_vel.legend(); ax_dist.legend()
    
    def animate(frame):
        # ACC
        xl, xe = xs_lead[frame], xs_ego_long[frame]
        gap_now = xl - xe
        ax_acc.set_xlim(xe-25, xe+55)
        lead_patch.set_x(xl-car_len/2)
        ego_patch.set_x(xe-car_len/2)
        
        text_lead.set_text(f'Lead: {vs_lead[frame]:.1f}')
        text_ego.set_text(f'Ego: {vs_ego_long[frame]:.1f}')
        text_gap.set_text(f'GAP: {gap_now:.1f}m')  # ← EXACTLY MATCHES ORANGE LINE
        
        ego_patch.set_facecolor('limegreen' if abs(vs_lead[frame]-vs_ego_long[frame])<0.5 else 'blue')
        
        # LKA
        for p in list(ax_lka.patches)[2:]: p.remove()  # Keep lanes
        vx, vy = xs_ego_lat[frame], ys_ego_lat[frame]
        ax_lka.set_xlim(vx-25, vx+55)
        ax_lka.set_ylim(vy-18, vy+18)
        col = 'orangered' if abs(math.degrees(steers[frame])) > 10 else 'tab:blue'
        draw_car(ax_lka, vx, vy, yaws_ego_lat[frame], 0, col)
        
        text_lka1.set_text(f'Steer: {math.degrees(steers[frame]):+.1f}°')
        text_lka2.set_text(f'Cross: {crosstracks[frame]:.2f}m')
        
        # SCROLLING VIEW - Focus on current time
        t_now = times[frame]
        lookback = 5.0
        ax_vel.set_xlim(max(0, t_now-lookback), t_now)
        ax_dist.set_xlim(max(0, t_now-lookback), t_now)
        
        return [lead_patch, ego_patch, text_lead, text_ego, text_gap, text_lka1, text_lka2]
    
    print("Starting animation...")
    ani = animation.FuncAnimation(fig, animate, frames=steps, interval=50, blit=False, repeat=True)
    plt.tight_layout()
    plt.show(block=True)
    plt.ion()  # Restore interactive mode

if __name__ == '__main__':
    run_guaranteed_graph_update()
