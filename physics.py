import numpy as np

MU = 398600.4418       # km³/s²
RE = 6378.137          # km
J2 = 1.08263e-3
G0 = 9.80665 / 1000   # km/s²

def j2_acceleration(r):
    x, y, z = r
    r_mag = np.linalg.norm(r)
    factor = (3/2) * J2 * MU * RE**2 / r_mag**5
    z_ratio = (z / r_mag)**2
    ax = factor * x * (5 * z_ratio - 1)
    ay = factor * y * (5 * z_ratio - 1)
    az = factor * z * (5 * z_ratio - 3)
    return np.array([ax, ay, az])

def derivatives(state):
    r = state[:3]
    v = state[3:]
    r_mag = np.linalg.norm(r)
    a_gravity = -MU / r_mag**3 * r
    a_j2 = j2_acceleration(r)
    a_total = a_gravity + a_j2
    return np.concatenate([v, a_total])

def rk4_step(state, dt):
    k1 = derivatives(state)
    k2 = derivatives(state + 0.5 * dt * k1)
    k3 = derivatives(state + 0.5 * dt * k2)
    k4 = derivatives(state + dt * k3)
    return state + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)

def propagate(state, total_seconds, dt=10.0):
    steps = int(total_seconds / dt)
    for _ in range(steps):
        state = rk4_step(state, dt)
    return state

def propagate_with_history(state, total_seconds, dt=10.0):
    history = [state.copy()]
    steps = int(total_seconds / dt)
    for _ in range(steps):
        state = rk4_step(state, dt)
        history.append(state.copy())
    return np.array(history)


# ---- SANITY CHECK ----
if __name__ == "__main__":
    # A satellite at 400km altitude, moving at correct orbital speed
    start = np.array([6778.0, 0.0, 0.0,   # position: x=6778km, y=0, z=0
                      0.0, 7.669, 0.0])    # velocity: moving in y direction

    print("Start position (km from Earth center):", np.linalg.norm(start[:3]))

    # Propagate for one full orbit (~90 minutes = 5400 seconds)
    end = propagate(start, 5400)

    print("End position   (km from Earth center):", np.linalg.norm(end[:3]))
    print("End x, y, z:", end[:3].round(2))
    print("End vx, vy, vz:", end[3:].round(4))