"""
Week 2–4: E-puck robot navigation controller.

Reads commands from the supervisor via customData field (JSON):
  {'type': 'move',  'target': [x, z]}  – navigate to world coordinate
  {'type': 'idle'}                      – stop in place
  {'type': 'back'}                      – reverse briefly (unstick)

Uses onboard GPS + Compass for accurate self-localisation.
Proportional heading controller drives left/right wheel motors.
"""

import json
import math

from controller import Robot

# ---------- tuneable constants ----------
MAX_SPEED       = 6.28          # rad/s  (E-puck max ~6.28)
TURN_GAIN       = 4.0           # proportional gain for heading error
WAYPOINT_THRESH = 0.12          # metres – waypoint considered reached
REVERSE_SPEED   = -3.0          # rad/s for 'back' command
BACK_DURATION   = 0.4           # seconds to reverse
# ----------------------------------------


def _normalise_angle(angle: float) -> float:
    """Wrap angle to (–π, π]."""
    while angle >  math.pi:
        angle -= 2 * math.pi
    while angle <= -math.pi:
        angle += 2 * math.pi
    return angle


def _compass_heading(compass_vals) -> float:
    """
    Convert raw Compass values to robot heading in world frame.
    Webots Compass points to magnetic north along the -Z world axis by default.
    heading = atan2(north_x, -north_z) gives bearing from +X axis (East).
    """
    # compass_vals = [x, y, z]
    return math.atan2(compass_vals[0], -compass_vals[2])


class RobotController:
    def __init__(self):
        self.robot     = Robot()
        self.timestep  = int(self.robot.getBasicTimeStep())

        # Sensors
        self.gps     = self.robot.getDevice('gps')
        self.compass = self.robot.getDevice('compass')
        self.gps.enable(self.timestep)
        self.compass.enable(self.timestep)

        # Motors (velocity mode)
        self.left_motor  = self.robot.getDevice('left wheel motor')
        self.right_motor = self.robot.getDevice('right wheel motor')
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        self._set_speeds(0.0, 0.0)

        # State
        self._cmd_type:  str   = 'idle'
        self._target_x:  float = 0.0
        self._target_z:  float = 0.0
        self._back_timer: float = 0.0   # seconds remaining in reverse
        self._last_cmd:  str   = ''

    # ------------------------------------------------------------------
    # Motor helpers
    # ------------------------------------------------------------------

    def _set_speeds(self, left: float, right: float):
        self.left_motor.setVelocity(max(-MAX_SPEED, min(MAX_SPEED, left)))
        self.right_motor.setVelocity(max(-MAX_SPEED, min(MAX_SPEED, right)))

    # ------------------------------------------------------------------
    # Command parsing
    # ------------------------------------------------------------------

    def _parse_custom_data(self):
        raw = self.robot.getCustomData()
        if not raw or raw == self._last_cmd:
            return
        self._last_cmd = raw
        try:
            cmd = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return

        cmd_type = cmd.get('type', 'idle')
        if cmd_type == 'move':
            target = cmd.get('target', [0.0, 0.0])
            self._cmd_type = 'move'
            self._target_x = float(target[0])
            self._target_z = float(target[1])
        elif cmd_type == 'back':
            self._cmd_type  = 'back'
            self._back_timer = BACK_DURATION
        else:
            self._cmd_type = 'idle'

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def _navigate(self, pos, heading):
        """Drive toward current target waypoint using P-controller."""
        dx = self._target_x - pos[0]
        dz = self._target_z - pos[2]
        dist = math.sqrt(dx * dx + dz * dz)

        if dist < WAYPOINT_THRESH:
            self._set_speeds(0.0, 0.0)
            self._cmd_type = 'idle'
            return

        target_heading = math.atan2(dx, -dz)   # +X east, -Z north convention
        error          = _normalise_angle(target_heading - heading)

        # Slow down when turning sharply
        speed_scale = max(0.2, 1.0 - abs(error) / math.pi)
        forward     = MAX_SPEED * speed_scale

        turn = TURN_GAIN * error
        left  = forward - turn
        right = forward + turn
        self._set_speeds(left, right)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        dt = self.timestep / 1000.0   # seconds per step

        while self.robot.step(self.timestep) != -1:
            self._parse_custom_data()

            pos     = self.gps.getValues()        # [x, y, z]
            compass = self.compass.getValues()     # [x, y, z]
            heading = _compass_heading(compass)

            if self._cmd_type == 'move':
                self._navigate(pos, heading)

            elif self._cmd_type == 'back':
                self._back_timer -= dt
                if self._back_timer > 0:
                    self._set_speeds(REVERSE_SPEED, REVERSE_SPEED)
                else:
                    self._set_speeds(0.0, 0.0)
                    self._cmd_type = 'idle'

            else:   # idle
                self._set_speeds(0.0, 0.0)


if __name__ == '__main__':
    RobotController().run()
