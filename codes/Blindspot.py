import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Wedge

# Parameters
blindspot_radius = 4.0   # meters
object_pos = (-2.5, 2.0) # x, y in meters (left rear)

fig, ax = plt.subplots(figsize=(6, 6))

# Draw car (top-down)
car = Rectangle((-1, -2), 2, 4, edgecolor='black', facecolor='lightgray')
ax.add_patch(car)

# Blind-spot zones (left & right rear quarter)
left_zone = Wedge(center=(-1, 0), r=blindspot_radius, theta1=120, theta2=240,
                  color='orange', alpha=0.3, label='Blind spot')
right_zone = Wedge(center=(1, 0), r=blindspot_radius, theta1=-60, theta2=60,
                   color='orange', alpha=0.3)
ax.add_patch(left_zone)
ax.add_patch(right_zone)

# Object
obj = Circle(object_pos, 0.3, color='red', label='Detected object')
ax.add_patch(obj)

# Formatting
ax.set_aspect('equal')
ax.set_xlim(-6, 6)
ax.set_ylim(-6, 6)
ax.set_title('Blind-Spot Visualization (Top View)')
ax.set_xlabel('Meters')
ax.set_ylabel('Meters')
ax.legend(loc='upper right')
ax.grid(True)

plt.show()