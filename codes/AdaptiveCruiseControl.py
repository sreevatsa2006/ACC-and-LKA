"""Adaptive Cruise Control (ACC) - visual, working simulation

This script simulates a lead vehicle and an ego vehicle on a 1D road. The ego
vehicle runs a simple ACC controller that blends speed tracking with spacing
control (safe time gap). A Matplotlib animation shows the two vehicles, and
bottom plots show velocity and spacing over time.

Run:
	python AdaptiveCruiseControl.py

Notes:
 - Requires: numpy, matplotlib
 - The simulation uses a simple PD-like controller and saturates accel.
"""

import argparse
import math
import sys
from collections import deque

import matplotlib.pyplot as plt # type: ignore
import matplotlib.patches as patches # type: ignore
import matplotlib.animation as animation # type: ignore
import numpy as np # type: ignore


class LeadVehicle:
	def __init__(self, x0=100.0, v0=20.0):
		self.x = x0
		self.v = v0

	def step(self, t, dt):
		"""Simple scripted behavior: mostly constant speed with occasional
		braking/acceleration events to exercise the ACC."""
		# periodic slowdowns
		self.v += 0.0
		# create a braking pulse every 12 seconds
		pulse = 4.0 * math.exp(-0.5 * ((t % 12.0) - 6.0) ** 2 / 1.5)
		# pulse reduces speed (braking), but keep v >= 0
		self.v = max(0.0, self.v - 0.15 * pulse)
		self.x += self.v * dt


class EgoVehicle:
	def __init__(self, x0=0.0, v0=22.0):
		self.x = x0
		self.v = v0

	def step(self, acc, dt):
		# simple kinematic Euler step with acceleration limits
		self.v += acc * dt
		if self.v < 0:
			self.v = 0.0
		self.x += self.v * dt


def acc_control(ego: EgoVehicle, lead: LeadVehicle, params):
	"""Compute acceleration for the ego vehicle using a spacing policy.

	Controller "spec":
	- desired speed v_des
	- spacing s_des = s0 + T_gap * v_ego
	- PD on spacing error combined with a cruising term toward v_des
	"""

	# spacing measurement
	gap = lead.x - ego.x
	# desired spacing
	s_des = params['s0'] + params['T_gap'] * ego.v
	# spacing error (positive means too far behind)
	e = gap - s_des

	# velocity error relative to lead
	dv = lead.v - ego.v

	# compute spacing control term (PD)
	a_spacing = params['Kp'] * e + params['Kd'] * dv

	# cruising toward desired speed when spacing is large
	a_cruise = params['Kc'] * (params['v_des'] - ego.v)

	# blend: when gap is small, spacing term dominates; when large, cruising
	# We'll use a sigmoid-like weighting based on gap
	w = 1.0 / (1.0 + math.exp((gap - (s_des + 10.0)) / 2.0))
	a = w * a_spacing + (1.0 - w) * a_cruise

	# saturate acceleration
	a = max(params['a_min'], min(params['a_max'], a))
	return a, gap, s_des


def run_simulation(total_time=40.0, dt=0.05, show_animation=True, speed=1.5):
	# simulation objects
	lead = LeadVehicle(x0=60.0, v0=100.0)
	ego = EgoVehicle(x0=0.0, v0=120.0)

	# controller parameters
	params = {
		'v_des': 22.0,  # desired speed (m/s)
		's0': 4.0,      # minimum distance (m)
		'T_gap': 1.5,   # time gap (s)
		'Kp': 0.8,      # spacing P
		'Kd': 0.6,      # spacing D (on relative velocity)
		'Kc': 0.5,      # cruising gain
		'a_min': -6.0,  # comfortable braking limit (m/s^2)
		'a_max': 2.5,   # acceleration limit (m/s^2)
	}

	steps = int(total_time / dt)
	times = np.linspace(0, total_time, steps)

	xs_lead = np.zeros(steps)
	xs_ego = np.zeros(steps)
	vs_lead = np.zeros(steps)
	vs_ego = np.zeros(steps)
	gaps = np.zeros(steps)
	s_des_arr = np.zeros(steps)
	accs = np.zeros(steps)

	for i, t in enumerate(times):
		# lead updates first (so ego reacts to new lead position)
		lead.step(t, dt)
		a, gap, s_des = acc_control(ego, lead, params)
		ego.step(a, dt)

		xs_lead[i] = lead.x
		xs_ego[i] = ego.x
		vs_lead[i] = lead.v
		vs_ego[i] = ego.v
		gaps[i] = gap
		s_des_arr[i] = s_des
		accs[i] = a

	if show_animation:
		show_results(times, xs_lead, xs_ego, vs_lead, vs_ego, gaps, s_des_arr, accs, dt, speed)

	return times, xs_lead, xs_ego, vs_lead, vs_ego, gaps, s_des_arr, accs


def show_results(t, xL, xE, vL, vE, gaps, s_des, accs, dt, speed):
	# set up figure with 3 panels: animation + velocity + gap
	fig = plt.figure(constrained_layout=True, figsize=(10, 6))
	gs = fig.add_gridspec(3, 2)

	ax_anim = fig.add_subplot(gs[0:2, :])
	ax_v = fig.add_subplot(gs[2, 0])
	ax_gap = fig.add_subplot(gs[2, 1])

	road_y = 0.0
	ax_anim.set_ylim(-3, 3)
	# show a sliding window of the road so animation stays centered
	window = 80.0

	# vehicle patches
	car_len = 4.5
	car_h = 1.6
	lead_patch = patches.Rectangle((0, -car_h / 2), car_len, car_h, fc='red')
	ego_patch = patches.Rectangle((0, -car_h / 2), car_len, car_h, fc='blue')
	ax_anim.add_patch(lead_patch)
	ax_anim.add_patch(ego_patch)
	ax_anim.axhline(road_y, color='k', lw=0.5)

	# on-screen speed readouts (fraction coordinates)
	speed_text_lead = ax_anim.text(0.02, 0.92, '', transform=ax_anim.transAxes, fontsize=10, color='red')
	speed_text_ego = ax_anim.text(0.02, 0.86, '', transform=ax_anim.transAxes, fontsize=10, color='blue')
	# braking indicator near the ego vehicle (data coords)
	ego_status_text = ax_anim.text(0, 1.6, '', ha='center', va='bottom', fontsize=10, color='red')

	ax_v.set_title('Velocity (m/s)')
	ax_v.set_xlabel('Time (s)')
	ax_v.set_ylabel('v')
	ax_v.grid(True)
	v_line_lead, = ax_v.plot([], [], color='r', label='lead')
	v_line_ego, = ax_v.plot([], [], color='b', label='ego')
	ax_v.legend()

	ax_gap.set_title('Gap and Desired Spacing (m)')
	ax_gap.set_xlabel('Time (s)')
	ax_gap.set_ylabel('m')
	ax_gap.grid(True)
	gap_line, = ax_gap.plot([], [], color='g', label='gap')
	sdes_line, = ax_gap.plot([], [], color='orange', ls='--', label='s_des')
	ax_gap.legend()

	# traces
	max_t = t[-1]
	ax_v.set_xlim(0, max_t)
	ax_gap.set_xlim(0, max_t)
	ax_v.set_ylim(0, max(max(vL.max(), vE.max()) * 1.2, 1))
	ax_gap.set_ylim(0, max((gaps.max(), s_des.max())) * 1.4)

	# buffers for incremental plotting
	past = 2000
	buf_t = deque(maxlen=past)
	buf_vl = deque(maxlen=past)
	buf_ve = deque(maxlen=past)
	buf_gap = deque(maxlen=past)
	buf_sdes = deque(maxlen=past)

	def init():
		v_line_lead.set_data([], [])
		v_line_ego.set_data([], [])
		gap_line.set_data([], [])
		sdes_line.set_data([], [])
		speed_text_lead.set_text('')
		speed_text_ego.set_text('')
		ego_status_text.set_text('')
		return lead_patch, ego_patch, v_line_lead, v_line_ego, gap_line, sdes_line, speed_text_lead, speed_text_ego, ego_status_text

	def update(frame):
		# frame is index into arrays
		xl = xL[frame]
		xe = xE[frame]
		# center window on ego
		left = xe - 10
		right = left + window
		ax_anim.set_xlim(left, right)

		# update patches (rectangle anchored at left)
		lead_patch.set_x(xl - car_len / 2)
		ego_patch.set_x(xe - car_len / 2)

		# update on-screen speed text (fraction coords)
		speed_text_lead.set_text(f'Lead speed: {vL[frame]:.1f} m/s')
		speed_text_ego.set_text(f'Ego speed: {vE[frame]:.1f} m/s')

		# show ego braking status above the ego vehicle in data coordinates
		a_now = accs[frame]
		if a_now < -0.5:
			ego_patch.set_facecolor('orangered')
			ego_status_text.set_text(f'Braking: {a_now:.1f} m/s²')
		else:
			ego_patch.set_facecolor('blue')
			ego_status_text.set_text('')
		ego_status_text.set_x(xe)

		# update time series
		buf_t.append(t[frame])
		buf_vl.append(vL[frame])
		buf_ve.append(vE[frame])
		buf_gap.append(gaps[frame])
		buf_sdes.append(s_des[frame])

		v_line_lead.set_data(buf_t, buf_vl)
		v_line_ego.set_data(buf_t, buf_ve)
		gap_line.set_data(buf_t, buf_gap)
		sdes_line.set_data(buf_t, buf_sdes)

		return lead_patch, ego_patch, v_line_lead, v_line_ego, gap_line, sdes_line, speed_text_lead, speed_text_ego, ego_status_text

	# compute animation interval so playback speed scales with `speed`:
	# real_time_interval_ms = dt*1000, we divide by speed to play faster when speed>1
	interval_ms = max(1, int(dt * 1000.0 / max(1e-6, speed)))
	ani = animation.FuncAnimation(fig, update, frames=len(t), init_func=init,
								  blit=False, interval=interval_ms)

	plt.suptitle('Adaptive Cruise Control Simulation')
	plt.show()


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--time', type=float, default=40.0, help='total sim time (s)')
	parser.add_argument('--dt', type=float, default=0.05, help='time step (s)')
	parser.add_argument('--speed', type=float, default=1.5, help='playback speed multiplier (>1 = faster)')
	args = parser.parse_args()

	run_simulation(total_time=args.time, dt=args.dt, show_animation=True, speed=args.speed)


if __name__ == '__main__':
	main()

