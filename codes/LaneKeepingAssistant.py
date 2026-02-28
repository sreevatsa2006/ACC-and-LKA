"""LaneKeepingAssistant prototype

Top-down visualization of a single vehicle using a Stanley-style lateral
controller to follow a lane centerline. The simulation includes a simulated
body-roll disturbance which produces lateral drift; the controller compensates
and keeps the vehicle centered in the lane.

Run:
    python LaneKeepingAssistant.py

Requirements: numpy, matplotlib
"""

import math
import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
import matplotlib.animation as animation # type: ignore
from matplotlib.patches import Polygon # type: ignore


def generate_centerline(length=300.0, n=2000):
    # S-shaped path with sharp-ish turns using tanh transitions
    x = np.linspace(0, length, n)
    y = 12.0 * np.tanh((x - length * 0.25) / 6.0) - 12.0 * np.tanh((x - length * 0.75) / 6.0)
    # compute tangent heading
    dx = np.gradient(x)
    dy = np.gradient(y)
    yaw = np.arctan2(dy, dx)
    return x, y, yaw


class Vehicle:
    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=15.0, L=2.8):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.v = v
        self.L = L

    def step(self, delta, lateral_disturbance, dt):
        # bicycle kinematic model (front-wheel steering)
        max_delta = math.radians(35)
        delta = max(-max_delta, min(max_delta, delta))
        # yaw update
        self.yaw += (self.v / self.L) * math.tan(delta) * dt
        # position update
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt
        # apply lateral disturbance (simulating roll-induced lateral shift)
        self.y += lateral_disturbance * dt


def nearest_path_index(px, py, path_x, path_y, last_idx=0, search_radius=200):
    """Find nearest index to (px,py) searching locally around last_idx.

    This avoids jumping to distant path points which can cause the controller
    to drive to a wrong target and cross lane lines.
    """
    N = len(path_x)
    # define window
    start = max(0, last_idx - search_radius)
    end = min(N, last_idx + search_radius)
    d2 = (path_x[start:end] - px) ** 2 + (path_y[start:end] - py) ** 2
    idx_local = int(np.argmin(d2))
    return start + idx_local


def stanley_control(vehicle, path_x, path_y, path_yaw, last_idx=0, k=1.0, k_soft=1.0):
    # find nearest point using a local search to prevent index jumps
    idx = nearest_path_index(vehicle.x, vehicle.y, path_x, path_y, last_idx=last_idx, search_radius=300)

    # choose a lookahead point ahead of the nearest to make steering smoother
    lookahead_pts = max(1, int(vehicle.v * 0.3))
    target_idx = min(len(path_x) - 1, idx + lookahead_pts)

    # path heading and heading error (use target index for heading)
    path_theta = path_yaw[target_idx]
    heading_error = path_theta - vehicle.yaw
    # wrap to [-pi, pi]
    heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi

    # cross track error: signed lateral distance to the path at the target index
    dx = path_x[target_idx] - vehicle.x
    dy = path_y[target_idx] - vehicle.y
    perp = np.array([-math.sin(path_theta), math.cos(path_theta)])
    cross_track = dx * perp[0] + dy * perp[1]

    # Stanley control law with lookahead target
    steer = heading_error + math.atan2(k * cross_track, vehicle.v + k_soft)
    # normalize steer
    steer = (steer + math.pi) % (2 * math.pi) - math.pi

    return steer, cross_track, heading_error, target_idx


def draw_car(ax, vehicle, roll_angle, color='tab:blue'):
    # car rectangle corners in body frame
    L = 4.5
    W = 1.8
    corners = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
    # rotate by yaw
    c = math.cos(vehicle.yaw)
    s = math.sin(vehicle.yaw)
    R = np.array([[c, -s], [s, c]])
    body_pts = (corners @ R.T) + np.array([vehicle.x, vehicle.y])
    poly = Polygon(body_pts, closed=True, fc=color, ec='k', alpha=0.9)
    ax.add_patch(poly)

    # draw heading arrow
    hx = vehicle.x + 0.6 * L * math.cos(vehicle.yaw)
    hy = vehicle.y + 0.6 * L * math.sin(vehicle.yaw)
    ax.arrow(vehicle.x, vehicle.y, hx - vehicle.x, hy - vehicle.y, head_width=0.6, head_length=0.8, fc='k', ec='k')

    # draw a roll indicator (a small tilted bar above the car center)
    # roll_angle in radians: positive -> roll right
    roll_bar_len = 2.2
    # place bar above car in local body frame (at z-visual offset)
    rx = vehicle.x
    ry = vehicle.y
    # represent roll by rotating a small bar around vehicle yaw axis and then tilting visually
    bar_pts = np.array([[-roll_bar_len / 2, 2.2], [roll_bar_len / 2, 2.2]])
    bar_rot = (bar_pts @ R.T) + np.array([rx, ry])
    # color intensity proportional to roll magnitude
    roll_deg = math.degrees(roll_angle)
    ax.plot(bar_rot[:, 0], bar_rot[:, 1], color='darkorange' if abs(roll_deg) > 3 else 'gray', lw=3)
    ax.text(vehicle.x, vehicle.y + 2.8, f'roll {roll_deg:+.1f}°', ha='center', fontsize=8)


def run_assistant(total_time=40.0, dt=0.03):
    path_x, path_y, path_yaw = generate_centerline(length=300.0, n=4000)

    # initialize vehicle on the centerline so it starts inside the lane
    init_x = 5.0
    idx0 = nearest_path_index(init_x, 0.0, path_x, path_y, last_idx=0)
    veh = Vehicle(x=path_x[idx0], y=path_y[idx0], yaw=path_yaw[idx0], v=16.0)

    # controller gains
    k_stanley = 2.0

    # roll disturbance parameters (simulated)
    roll_amp = math.radians(6.0)  # peak roll angle (radians)
    roll_freq = 0.45  # Hz (slow body roll oscillation)
    # reduce mapping from roll to lateral disturbance and clamp it so the car
    # won't get pushed out of lane
    roll_to_lateral = 0.35  # factor converting roll to lateral drift (m/s per rad)
    max_lateral_dist = 0.6  # maximum lateral disturbance (m/s)

    # storage arrays for plotting
    steps = int(total_time / dt)
    xs = np.zeros(steps)
    ys = np.zeros(steps)
    yaws = np.zeros(steps)
    rolls = np.zeros(steps)
    steers = np.zeros(steps)
    crosstracks = np.zeros(steps)

    for i in range(steps):
        t = i * dt
        # simulate body roll
        roll = roll_amp * math.sin(2 * math.pi * roll_freq * t)
        # convert roll to a lateral disturbance velocity (simulating roll-induced lateral drift)
        lateral_dist = roll_to_lateral * roll

        steer, cross_track, heading_error, new_idx = stanley_control(
            veh, path_x, path_y, path_yaw, last_idx=idx0, k=k_stanley, k_soft=1.0)
        idx0 = new_idx

        # clamp lateral disturbance to avoid excessive push
        lateral_dist = max(-max_lateral_dist, min(max_lateral_dist, lateral_dist))
        veh.step(steer, lateral_disturbance=lateral_dist, dt=dt)

        xs[i] = veh.x
        ys[i] = veh.y
        yaws[i] = veh.yaw
        rolls[i] = roll
        steers[i] = steer
        crosstracks[i] = cross_track

    # Visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_aspect('equal')
    ax.plot(path_x, path_y, color='gray', lw=2, label='lane center')
    lane_width = 3.6
    # draw lane boundaries (offset by normals)
    nx = -np.sin(path_yaw)
    ny = np.cos(path_yaw)
    left_x = path_x + nx * (lane_width / 2)
    left_y = path_y + ny * (lane_width / 2)
    right_x = path_x - nx * (lane_width / 2)
    right_y = path_y - ny * (lane_width / 2)
    ax.plot(left_x, left_y, color='black', lw=1)
    ax.plot(right_x, right_y, color='black', lw=1)

    car_patch = None
    txt = ax.text(0.02, 0.95, '', transform=ax.transAxes)
    info = ax.text(0.02, 0.90, '', transform=ax.transAxes)

    # set view limits initially
    ax.set_xlim(-10, 80)
    ax.set_ylim(-30, 30)
    ax.set_title('Lane Keeping Assistant Prototype (Stanley controller)')

    def update(frame):
        # remove previously drawn car patches (keep lane lines)
        for p in list(ax.patches):
            p.remove()
        # center view around vehicle
        vx = xs[frame]
        vy = ys[frame]
        ax.set_xlim(vx - 30, vx + 50)
        ax.set_ylim(vy - 24, vy + 24)

        # draw vehicle
        col = 'tab:blue'
        if steers[frame] > math.radians(10) or steers[frame] < math.radians(-10):
            col = 'orangered'
        draw_car(ax, Vehicle(x=xs[frame], y=ys[frame], yaw=yaws[frame], v=0.0), rolls[frame], color=col)

        txt.set_text(f't={frame*dt:.1f}s  steer={math.degrees(steers[frame]):+.1f}°')
        info.set_text(f'cross-track={crosstracks[frame]:+.2f} m')

        return ax.patches + [txt, info]

    ani = animation.FuncAnimation(fig, update, frames=steps, interval=max(1, int(dt * 1000 / 1.4)), blit=False)
    plt.show()


if __name__ == '__main__':
    run_assistant(total_time=40.0, dt=0.03)
