"""Whole-patch reachability planning and braking for the wall-painting demo."""
import mujoco
import numpy as np


class StandoffPlanner:
    def __init__(self, model, ik, scene, contract):
        self.model, self.ik, self.scene, self.contract = model, ik, scene, contract
        self.scratch = mujoco.MjData(model)
        self.samples = np.array([[scene.wall_x-scene.brush_radius, y, z]
                                 for y in np.linspace(scene.patch_y-scene.patch_width/2, scene.patch_y+scene.patch_width/2, 5)
                                 for z in np.linspace(scene.patch_z-scene.patch_height/2-.006, scene.patch_z+scene.patch_height/2+.006, 5)])

    def check_pose(self, data, *, base_x=None, base_y=None, offsets=(0.,)):
        self.scratch.qpos[:] = data.qpos
        if base_x is not None:
            self.scratch.qpos[0] = base_x
        if base_y is not None:
            self.scratch.qpos[1] = base_y
        nominal_x = self.scratch.qpos[0]
        positions, errors, sigmas, angles = [], [], [], []
        for dx in offsets:
            self.scratch.qpos[0] = nominal_x+dx
            q = self.ik.preferred.copy()
            for point in self.samples:
                q = self.ik.solve(self.scratch, point, q, iterations=45)
                position = self.ik.data.site_xpos[self.ik.site]
                errors.append(float(np.linalg.norm(position-point)))
                angles.append(float(np.arccos(np.clip(self.ik.data.site_xmat[self.ik.site][0], -1., 1.))))
                positions.append(q.copy())
                mujoco.mj_jacSite(self.model, self.ik.data, self.ik.jp, self.ik.jr, self.ik.site)
                sigmas.append(float(np.linalg.svd(self.ik.jp[:, self.ik.dadr], compute_uv=False)[-1]))
        q = np.array(positions)
        margin = np.minimum(q-self.contract.lower[18:], self.contract.upper[18:]-q)
        # Position, tool direction, joint clearance and singularity constraints all apply.
        feasible = max(errors) < .012 and min(sigmas) > .025 and max(angles) < np.deg2rad(35) and margin.min() >= .35
        cost = np.max(np.abs((q-self.ik.preferred)/[1., .8, 1., 1., 1.]))
        cost += .15*np.mean((q-self.ik.preferred)**2) + 15*max(errors) + .012/min(sigmas)
        return dict(feasible=bool(feasible), score=float(cost), samples=len(q),
                    max_position_error_m=max(errors), min_jacobian_singular_value=min(sigmas),
                    max_tool_normal_angle_deg=float(np.rad2deg(max(angles))),
                    min_joint_margin_deg=float(np.rad2deg(margin.min())),
                    joint_min_deg=np.rad2deg(q.min(0)).tolist(), joint_max_deg=np.rad2deg(q.max(0)).tolist())

    def plan(self, data, *, base_y=None):
        candidates = []
        for gap in np.arange(.36, .701, .02):
            result = self.check_pose(data, base_x=self.scene.wall_x-gap, base_y=base_y, offsets=(-.025, 0., .025))
            candidates.append(dict(distance_m=round(float(gap), 3), **result))
        feasible = [c for c in candidates if c['feasible']]
        if not feasible:
            raise ValueError('No safe standing distance covers the entire paint patch; change the patch or tool')
        chosen = min(feasible, key=lambda c: c['score'])
        print(f"Planned wall gap {chosen['distance_m']:.3f} m, worst joint margin {chosen['min_joint_margin_deg']:.1f} deg", flush=True)
        return dict(**chosen, base_position_allowance_m=.025, candidates=candidates)


class ApproachController:
    """Velocity-damped approach followed by a latched zero-velocity stop."""
    def __init__(self, min_forward=0.):
        self.min_forward = min_forward
        self.velocity = np.zeros(2)
        self.yaw_rate = 0.
        self.previous = np.zeros(3)

    def observe(self, velocity, yaw_rate):
        self.velocity += .12*(velocity-self.velocity)
        self.yaw_rate += .12*(yaw_rate-self.yaw_rate)

    def command(self, error, rotation, yaw, dt):
        vx = max(0., self.velocity[0])
        braking_distance = .005 + .22*vx + vx*vx/(2*.8)
        brake = error[0] <= braking_distance and abs(error[1]) < .06
        desired_world = np.array([np.clip(1.1*error[0]-.65*self.velocity[0], 0., .20),
                                  np.clip(.8*error[1]-.4*self.velocity[1], -.07, .07)])
        if error[0] > braking_distance:
            desired_world[0] = max(self.min_forward, desired_world[0])
        yaw_command = np.clip(-1.2*yaw-.3*self.yaw_rate, -.15, .15) if abs(yaw) > .025 else 0.
        desired = np.r_[rotation[:2, :2].T@desired_world, yaw_command]
        self.previous += np.clip(desired-self.previous, -.45*dt, .25*dt)
        if brake:
            self.previous[:] = 0.
        return self.previous.copy(), brake


class TransferController:
    """Feedback-controlled lateral repositioning with the brush stowed."""
    def __init__(self):
        self.previous = np.zeros(3)
        self.integral = np.zeros(3)

    def command(self, error, rotation, yaw, velocity, yaw_rate, dt):
        self.integral[:2] = np.clip(self.integral[:2]+error*dt*.25, -.15, .15)
        self.integral[2] = np.clip(self.integral[2]-yaw*dt*.25, -.15, .15)
        world = np.clip(1.5*error-.55*velocity+self.integral[:2], [-.30, -.22], [.22, .22])
        turn = np.clip(-2.5*yaw-.4*yaw_rate+self.integral[2], -.35, .35)
        target = np.r_[rotation[:2, :2].T@world, turn]
        self.previous += np.clip(target-self.previous, -.4*dt, .4*dt)
        stop = abs(error[1]) < .018+.25*abs(velocity[1]) and abs(error[0]) < .045
        if stop:
            self.previous[:] = 0.
        return self.previous.copy(), stop
