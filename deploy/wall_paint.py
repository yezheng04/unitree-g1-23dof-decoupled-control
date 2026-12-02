"""Closed-loop wall painting with the Isaac Lab 23DoF checkpoint in MuJoCo."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .common import Contract, Policy, ROOT, pelvis_imu, rotation_wxyz
from .sim2sim import build_model
from .wall_planning import StandoffPlanner, ApproachController, TransferController


class WallScene:
    wall_x = 1.20
    patch_y = -.32
    patch_z = 1.06
    patch_width = .20
    patch_height = .20
    brush_radius = .014
    brush_halfwidth = .025

    def __init__(self, patch_width=.20, patch_height=.20, patch_y=-.32, patch_z=1.06, *, brush_radius=.014, brush_halfwidth=.025, brush_mass=.08):
        values = [patch_width, patch_height, patch_y, patch_z, brush_radius, brush_halfwidth, brush_mass]
        if not np.isfinite(values).all() or min(patch_width, patch_height) < .06:
            raise ValueError('Patch dimensions must be finite and at least 6 cm')
        if abs(patch_y)+patch_width/2 > 1.35 or not .05 < patch_z-patch_height/2 < patch_z+patch_height/2 < 1.95:
            raise ValueError('Paint patch must fit inside the wall')
        self.patch_width, self.patch_height = patch_width, patch_height
        self.patch_y, self.patch_z = patch_y, patch_z
        if not .005 <= brush_radius <= .04 or not .01 <= brush_halfwidth <= .12:
            raise ValueError("Unsupported roller dimensions")
        self.brush_radius, self.brush_halfwidth = brush_radius, brush_halfwidth
        self.brush_mass = brush_mass
        if not .01 <= brush_mass <= 1.:
            raise ValueError("Invalid roller mass")

    def build(self, xml):
        world = xml.find('worldbody')
        ET.SubElement(world, 'geom', name='paint_wall', type='box',
                      pos=f'{self.wall_x + .025} 0 1.0', size='.025 1.4 1.0',
                      rgba='.87 .88 .86 1', friction='.25 .005 .0001')
        ET.SubElement(world, 'light', pos='-1 -2 3', dir='1 .4 -1', diffuse='.35 .35 .35', directional='true')
        hand = xml.find(".//body[@name='right_wrist_roll_rubber_hand']")
        tool = ET.SubElement(hand, 'body', name='paint_tool')
        ET.SubElement(tool, 'geom', name='brush_handle', type='capsule',
                      fromto='.13 0 0 .32 0 0', size='.009', mass='.04',
                      contype='0', conaffinity='0', rgba='.12 .15 .17 1')
        ET.SubElement(tool, 'geom', name='brush', type='capsule',
                      fromto=f'.32 {-self.brush_halfwidth} 0 .32 {self.brush_halfwidth} 0', size=str(self.brush_radius),
                      mass=str(self.brush_mass), rgba='.02 .72 .56 1', friction='.2 .005 .0001',
                      solref='-150 -15', solimp='.9 .95 .001')
        ET.SubElement(tool, 'site', name='brush_tip', pos='.32 0 0', size='.003', rgba='0 0 0 0')
        # Thin gold outline: visualization only, no extra collision geometry.
        for sign in (-1, 1):
            ET.SubElement(world, 'geom', type='box',
                          pos=f'{self.wall_x-.001} {self.patch_y+sign*self.patch_width/2} {self.patch_z}',
                          size=f'.001 .001 {self.patch_height/2+.001}', rgba='.72 .56 .22 1', contype='0', conaffinity='0')
            ET.SubElement(world, 'geom', type='box',
                          pos=f'{self.wall_x-.001} {self.patch_y} {self.patch_z+sign*self.patch_height/2}',
                          size=f'.001 {self.patch_width/2+.001} .001', rgba='.72 .56 .22 1', contype='0', conaffinity='0')
        floor = xml.find(".//geom[@name='floor']")
        floor.attrib.pop('material', None)
        floor.set('rgba', '.12 .16 .22 1')
        floor.set('group', '2')
        for geom in list(world.findall('geom')) + list(tool.findall('geom')):
            geom.set('group', '2')
        visual = xml.find('visual')
        visual.find('headlight').set('specular', '.2 .2 .2')
        visual.find('global').set('offwidth', '1280')
        visual.find('global').set('offheight', '720')


class ArmIK:
    """Bounded least-squares IK on a scratch state; never teleports the robot."""
    def __init__(self, model, qadr, dadr, contract):
        self.model = model
        self.data = mujoco.MjData(model)
        self.qadr, self.dadr = qadr[18:], dadr[18:]
        # Task posture envelope, inside the mechanical limits. Wrist roll and shoulder
        # yaw stay well away from the twisted branch used by the first demo.
        self.lower = np.maximum(contract.lower[18:]+.35, [-1.6, -1.2, -1.1, -.65, -1.35])
        self.upper = np.minimum(contract.upper[18:]-.35, [.75, .3, 1.1, 1.75, 1.35])
        self.preferred = np.array([-.4, -.45, 0., .25, .3])
        self.site = model.site('brush_tip').id
        self.jp, self.jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def solve(self, data, target, seed, *, iterations=30):
        from scipy.optimize import least_squares
        self.data.qpos[:] = data.qpos

        def residual(q):
            self.data.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.model, self.data)
            r = self.data.site_xmat[self.site].reshape(3, 3)
            return np.r_[self.data.site_xpos[self.site]-target,
                         .08*(r[:, 0]-[1., 0., 0.]), .04*(r[:, 1]-[0., 1., 0.])]

        fit = least_squares(residual, np.clip(seed, self.lower+1e-6, self.upper-1e-6),
                            bounds=(self.lower, self.upper), max_nfev=iterations,
                            ftol=1e-6, xtol=1e-6, gtol=1e-6)
        self.data.qpos[self.qadr] = fit.x
        mujoco.mj_forward(self.model, self.data)
        return fit.x


class PaintCoverage:
    """2 mm cells are colored only by a measured brush/wall contact footprint."""
    def __init__(self, scene, resolution=None):
        self.scene = scene
        self.require_wall_intersection = False
        nx = resolution or int(np.ceil(scene.patch_width/.002))
        nz = resolution or int(np.ceil(scene.patch_height/.002))
        self.mask = np.zeros((nz, nx), dtype=bool)
        ys = (np.arange(nx)+.5)/nx*scene.patch_width-scene.patch_width/2+scene.patch_y
        zs = (np.arange(nz)+.5)/nz*scene.patch_height-scene.patch_height/2+scene.patch_z
        self.yy, self.zz = np.meshgrid(ys, zs)

    def touch(self, position, axis, force):
        if force < .3:
            return
        direction = np.asarray(axis[1:])
        # Limit work to the roller footprint, so taller maps do not slow every substep.
        extent = self.scene.brush_halfwidth*np.abs(direction)+self.scene.brush_radius
        y0, y1 = np.searchsorted(self.yy[0], [position[1]-extent[0], position[1]+extent[0]], side='left')
        z0, z1 = np.searchsorted(self.zz[:, 0], [position[2]-extent[1], position[2]+extent[1]], side='left')
        region = np.s_[z0:min(z1+1, self.mask.shape[0]), y0:min(y1+1, self.mask.shape[1])]
        dy, dz = self.yy[region]-position[1], self.zz[region]-position[2]
        along = np.clip((dy*direction[0] + dz*direction[1]) / max(float(direction@direction), 1e-8), -self.scene.brush_halfwidth, self.scene.brush_halfwidth)
        dist2 = (dy-along*direction[0])**2 + (dz-along*direction[1])**2
        if self.require_wall_intersection:
            dx = self.scene.wall_x-position[0]
            along = np.clip(dx*axis[0]+dy*axis[1]+dz*axis[2],
                            -self.scene.brush_halfwidth,self.scene.brush_halfwidth)
            dist2 = (dx-along*axis[0])**2+(dy-along*axis[1])**2+(dz-along*axis[2])**2
        self.mask[region] |= dist2 <= self.scene.brush_radius**2

    @property
    def fraction(self):
        return float(self.mask.mean())


class PaintingDemo:
    def __init__(self, bundle, mjcf, *, scene=None):
        self.mjcf_path = mjcf
        self.contract = Contract(bundle/'deploy.json')
        self.policy = Policy(self.contract)
        self.scene = scene or WallScene()
        self.model, self.qadr, self.dadr, self.motors = build_model(self.contract, mjcf, scene_builder=self.scene.build)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:3] = [0., 0., .8]
        self.data.qpos[3:7] = [1., 0., 0., 0.]
        self.data.qpos[self.qadr] = self.contract.q_default
        mujoco.mj_forward(self.model, self.data)
        self.ik = ArmIK(self.model, self.qadr, self.dadr, self.contract)
        self.coverage = PaintCoverage(self.scene)
        self.last_action = np.zeros(13)
        self.arm_target = self.contract.q_default[18:].copy()
        self.stage, self.stage_start = 'SCAN', 0.
        self.events = [{'stage': self.stage, 'time': 0.}]
        self.precontact_clearance = .025
        self.height_command = .78
        self.force, self.raw_force = 0., 0.
        self.max_force = 0.
        self.paint_time = 0.
        self.touchup = None
        self.brush_id, self.wall_id = self.model.geom('brush').id, self.model.geom('paint_wall').id
        self.target_base = None
        self.planner = StandoffPlanner(self.model, self.ik, self.scene, self.contract)
        self.standoff_plan = None
        self.approach = ApproachController()
        self.parking_checks = None
        self.parking_state = None
        self.ready_arm = None
        self.rows = []
        self.qpos_trace, self.action_trace, self.observation_trace = [], [], []
        self.failure = None
        self.stable_time = 0.
        self.active_patch = self.scene
        self.stations = []
        self.station_index = 0
        self.completed_stations = []
        self.single_station_check = None
        self.transfer = TransferController()
        self.stage_trace = []
        self.station_trace = []
        self.contact_clearances = []
        self.height_profiles = {}
        self.height_adjustments = []
        self.height_trace = []
        self.height_target = .78

    def calibrate_heights(self):
        """Predict equilibrium poses with the same actor in a separate dynamics rollout.

        No candidate joint/base pose is ever written to the executing robot.
        The moderate squat range is deliberately narrower than the actor interface.
        """
        probe = PaintingDemo(self.contract.path.parent, self.mjcf_path, scene=self.scene)
        probe.data.qpos[:] = self.data.qpos
        probe.data.qvel[:] = self.data.qvel
        mujoco.mj_forward(probe.model, probe.data)
        probe.last_action = self.last_action.copy()
        probe.stage = 'CALIBRATION'
        origin = self.data.qpos.copy()
        for height in (.78, .68, .58, .50):
            for _ in range(600):
                probe.height_command += np.clip(height-probe.height_command, -.03*.02, .03*.02)
                probe.step()
                if probe.failure:
                    raise ValueError(f'Height calibration failed at {height}: {probe.failure}')
            tail = np.asarray(probe.rows[-100:])
            if np.ptp(tail[:, 3]) > .01 or np.linalg.norm(probe.data.qvel[:3]) > .04:
                raise ValueError(f'Height {height} did not settle in the dynamics preview')
            self.height_profiles[height] = dict(qpos=probe.data.qpos.copy(),
                                                base_z=float(probe.data.qpos[2]),
                                                drift_xy=(probe.data.qpos[:2]-origin[:2]).copy())
        # Nominal-height tasks retain the existing exact parking behavior.
        self.height_profiles[.78]['drift_xy'][:] = 0.

    def plan_stations(self):
        self.stations = []
        vertical = self.scene.patch_height > .22
        height_search = vertical or abs(self.scene.patch_z-1.06) > .04
        if height_search:
            self.calibrate_heights()
        else:
            self.height_profiles = {.78: dict(qpos=self.data.qpos.copy(), base_z=float(self.data.qpos[2]),
                                              drift_xy=np.zeros(2))}
        if self.scene.patch_width <= .22 and not height_search:
            base_y = self.scene.patch_y+.32
            plan = self.planner.plan(self.data, base_y=base_y)
            self.stations = [dict(scene=self.scene, plan=plan, base_y=base_y, height=.78)]
        else:
            # Diagnostic sampled fixed-pose coverage, not a continuous-space proof.
            checks = []
            for height, profile in self.height_profiles.items():
                scratch = mujoco.MjData(self.model)
                scratch.qpos[:] = profile['qpos']
                for y in np.linspace(self.scene.patch_y-.15, self.scene.patch_y+.45, 5):
                    for gap in np.arange(.38, .681, .04):
                        check = self.planner.check_pose(scratch, base_x=self.scene.wall_x-gap, base_y=y)
                        checks.append(dict(height_command_m=height, base_y=float(y), gap_m=float(gap), **check))
            self.single_station_check = dict(feasible=any(c['feasible'] for c in checks), candidates=checks)
            for local_width in (.22, .20, .18, .16):
                width = min(local_width, self.scene.patch_width)
                height = min(.20, self.scene.patch_height) if vertical else self.scene.patch_height
                ny = max(1, int(np.ceil((self.scene.patch_width-.03)/(width-.03))))
                nz = max(1, int(np.ceil((self.scene.patch_height-.03)/(height-.03))))
                centers_y = np.linspace(self.scene.patch_y-self.scene.patch_width/2+width/2,
                                        self.scene.patch_y+self.scene.patch_width/2-width/2, ny)
                centers_z = np.linspace(self.scene.patch_z+self.scene.patch_height/2-height/2,
                                        self.scene.patch_z-self.scene.patch_height/2+height/2, nz)
                planned = []
                try:
                    for z in centers_z:
                        for y in centers_y:
                            patch = WallScene(width, height, float(y), float(z))
                            base_y = float(y+.32)
                            planner = StandoffPlanner(self.model, self.ik, patch, self.contract)
                            options = sorted(self.height_profiles, key=lambda h: abs(h-(.78+z-1.06)))
                            for h in options:
                                scratch = mujoco.MjData(self.model)
                                scratch.qpos[:] = self.height_profiles[h]['qpos']
                                try:
                                    plan = planner.plan(scratch, base_y=base_y)
                                    break
                                except ValueError:
                                    pass
                            else:
                                raise ValueError('No validated height covers this tile')
                            planned.append(dict(scene=patch, plan=plan, base_y=base_y, height=h))
                except ValueError:
                    continue
                # Closest lateral station first, top to bottom within each column.
                # This includes standing back up before walking to the next column.
                current = float(self.data.qpos[1])
                while planned:
                    choice = min(planned, key=lambda p: (abs(p['base_y']-current), -p['scene'].patch_z))
                    self.stations.append(choice)
                    current = choice['base_y']
                    planned.remove(choice)
                break
            if not self.stations:
                raise ValueError('No reachable tile decomposition within validated height range [0.50, 0.78] m')
        self.activate_station(0)

    def activate_station(self, index):
        self.station_index = index
        station = self.stations[index]
        self.active_patch = station['scene']
        self.planner = StandoffPlanner(self.model, self.ik, self.active_patch, self.contract)
        self.standoff_plan = station['plan']
        self.working_base = np.array([self.scene.wall_x-self.standoff_plan['distance_m'], station['base_y']])
        self.height_target = station['height']
        # Account for the policy's measured backward drift during a squat.
        self.target_base = self.working_base-self.height_profiles[self.height_target]['drift_xy']
        self.paint_time = 0.
        self.touchup = None
        self.approach = ApproachController(min_forward=.12 if index or self.height_target < .78 else 0.)
        self.transfer = TransferController()

    def strip_coverage(self):
        region = self.tile_mask()
        return float(self.coverage.mask[region].mean())

    def tile_mask(self):
        patch = self.active_patch
        return ((abs(self.coverage.yy-patch.patch_y) <= patch.patch_width/2+1e-9)
                & (abs(self.coverage.zz-patch.patch_z) <= patch.patch_height/2+1e-9))

    def needs_touchup(self, local_coverage, finished):
        return (local_coverage > .995 and self.touchup is None) or finished

    def begin_touchup(self):
        missing = (~self.coverage.mask) & self.tile_mask()
        points = np.column_stack([self.coverage.yy[missing], self.coverage.zz[missing]])
        start = self.data.site_xpos[self.ik.site][1:].copy()
        target = points[np.argmin(np.linalg.norm(points-start, axis=1))]
        self.touchup = (start, target)
        self.paint_time = 0.

    def finish_strip(self):
        self.completed_stations.append(dict(index=self.station_index, time=self.data.time,
                                           base_position=self.data.qpos[:3].tolist(), height_command_m=self.height_command,
                                           local_coverage=self.strip_coverage(), global_coverage=self.coverage.fraction,
                                           parking=self.parking_state, checks=self.parking_checks))
        if self.station_index+1 == len(self.stations):
            if self.coverage.fraction >= 1.:
                self.transition('DONE')
            else:
                self.failure = 'uncovered_cells_between_stations'
        else:
            self.retract_start = self.data.site_xpos[self.ik.site].copy()
            self.retract_target = self.retract_start.copy()
            self.retract_target[0] -= .10
            self.transition('RETRACT')

    def transition(self, stage):
        self.stage, self.stage_start = stage, self.data.time
        self.stable_time = 0.
        self.events.append({'stage': stage, 'time': round(self.data.time, 3), 'station': self.station_index})
        print(f'{self.data.time:6.2f}s  {stage}  coverage={self.coverage.fraction:.1%} station={self.station_index+1}/{len(self.stations)}', flush=True)

    def brush_clearance(self):
        axis_x = self.data.site_xmat[self.ik.site].reshape(3, 3)[0, 1]
        return float(self.scene.wall_x-self.data.site_xpos[self.ik.site][0]
                     -self.scene.brush_radius-self.scene.brush_halfwidth*abs(axis_x))

    def brush_force(self):
        force = 0.
        result = np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if {contact.geom1, contact.geom2} == {self.brush_id, self.wall_id}:
                mujoco.mj_contactForce(self.model, self.data, i, result)
                force += max(0., result[0])
        return force

    def stroke(self, elapsed):
        if self.touchup is not None:
            start, end = self.touchup
            length = float(np.linalg.norm(end-start))
            fraction = min(1., elapsed*.015/max(length, 1e-6))
            return start+(end-start)*fraction, elapsed > length/.015+1.
        # Overlapping vertical passes scaled to the requested patch, with continuous connectors.
        half_span = self.active_patch.patch_width/2-.017
        passes = max(2, int(np.ceil(2*half_span/.0332))+1)
        ys = np.linspace(self.active_patch.patch_y-half_span, self.active_patch.patch_y+half_span, passes)
        zs = [self.active_patch.patch_z-self.active_patch.patch_height/2-.006,
              self.active_patch.patch_z+self.active_patch.patch_height/2+.006]
        points = []
        for i, y in enumerate(ys):
            points.extend([[y, zs[i%2]], [y, zs[1-i%2]]])
        points.append(points[0])  # Continuous return path if another pass is needed.
        distance = elapsed*.025
        for p, q in zip(np.array(points[:-1]), np.array(points[1:])):
            length = np.linalg.norm(q-p)
            if distance <= length:
                return p+(q-p)*distance/length, False
            distance -= length
        return np.array(points[-1]), True

    def prepare_reach(self):
        self.parking_checks = self.planner.check_pose(self.data)
        self.parking_checks['within_planned_distance'] = bool(
            abs(self.scene.wall_x-self.data.qpos[0]-self.standoff_plan['distance_m'])
            <= self.standoff_plan['base_position_allowance_m'])
        if not self.parking_checks['within_planned_distance']:
            # Squat drift depends on the incoming stance. Revalidate the measured
            # pose with a 1 cm fore/aft envelope instead of trusting its prediction.
            verified = self.planner.check_pose(self.data, offsets=(-.01, 0., .01))
            self.parking_checks.update(verified, accepted_by_actual_pose_recheck=verified['feasible'])
        if not self.parking_checks['feasible']:
            self.failure = 'parked_pose_not_reachable'
        else:
            start_yz, _ = self.stroke(0.)
            precontact = np.r_[self.scene.wall_x-self.scene.brush_radius-self.precontact_clearance, start_yz]
            self.ready_arm = self.ik.solve(self.data, precontact, self.ik.preferred, iterations=80)
            self.start_arm = self.arm_target.copy()
            self.parking_state = dict(distance_m=float(self.scene.wall_x-self.data.qpos[0]),
                                      filtered_speed_m_s=float(np.linalg.norm(self.approach.velocity)),
                                      filtered_yaw_rate_rad_s=float(self.approach.yaw_rate),
                                      position_error_m=float(np.linalg.norm(self.working_base-self.data.qpos[:2])))
            self.transition('REACH')

    def adjust_height(self, target):
        # Height commands are sent to the learned leg/waist actor, never to qpos.
        if self.force > .3 or self.brush_clearance() < .06:
            self.failure = 'brush_not_clear_during_height_change'
            return False
        self.height_command += float(np.clip(target-self.height_command, -.03*self.contract.dt, .03*self.contract.dt))
        expected = self.height_profiles[target]['base_z']
        stationary = (abs(self.height_command-target) < 1e-6
                      and abs(self.data.qpos[2]-expected) < .025
                      and np.linalg.norm(self.data.qvel[:3]) < .035
                      and np.linalg.norm(self.data.qvel[3:6]) < .08)
        self.stable_time = self.stable_time+self.contract.dt if stationary else 0.
        if self.stable_time > .8:
            self.height_adjustments.append(dict(time=self.data.time, target_m=target,
                                               actual_m=float(self.data.qpos[2]), stage=self.stage))
            return True
        if self.data.time-self.stage_start > 20.:
            self.failure = 'height_adjustment_timeout'
        return False

    def can_advance_paint(self):
        return .5 < self.force < 8.

    def task_command(self, command):
        return command

    def tip_velocity(self):
        return np.zeros(3)

    def orientation_torque(self, jac, null):
        return np.zeros(5)

    def step(self):
        c, d = self.contract, self.data
        arm_margin = np.minimum(d.qpos[self.qadr[18:]]-c.lower[18:], c.upper[18:]-d.qpos[self.qadr[18:]])
        if arm_margin.min() < .35:
            self.failure = 'arm_joint_margin_below_20deg'
            return
        t = d.time
        elapsed = t-self.stage_start
        rotation = rotation_wxyz(d.qpos[3:7])
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        error = self.target_base-d.qpos[:2] if self.target_base is not None else np.zeros(2)
        self.approach.observe(d.qvel[:2], d.qvel[5])
        command = np.zeros(3)
        if self.stage == 'SCAN' and elapsed >= 3.:
            try:
                self.plan_stations()
            except ValueError as exc:
                self.failure = f'workspace_planning_failed: {exc}'
                return
            self.transition('TRANSFER' if abs(self.target_base[1]-d.qpos[1]) > .08 else 'APPROACH')
        elif self.stage == 'APPROACH':
            command, brake = self.approach.command(error, rotation, yaw, c.dt)
            if brake:
                command[:] = 0.
                self.stable_time = 0.
                self.transition('SETTLE')
            elif elapsed > 25.:
                self.failure = 'approach_timeout'
        elif self.stage == 'SETTLE':
            # Latch zero command: no position integrator or small yaw corrections.
            stationary = np.linalg.norm(self.approach.velocity) < .045 and abs(self.approach.yaw_rate) < .08
            self.stable_time = self.stable_time+c.dt if stationary else 0.
            if elapsed > .8 and self.stable_time > .6:
                if abs(self.height_target-self.height_command) > .001:
                    self.transition('HEIGHT_ADJUST')
                else:
                    self.prepare_reach()
            elif elapsed > 8.:
                self.failure = 'settling_timeout'
        elif self.stage == 'HEIGHT_ADJUST':
            if self.adjust_height(self.height_target):
                self.prepare_reach()
        elif self.stage == 'STAND':
            if self.adjust_height(.78):
                self.activate_station(self.station_index+1)
                self.transition('TRANSFER')
        elif self.stage == 'TRANSFER':
            if abs(self.height_command-.78) > .001:
                self.failure = 'transfer_requires_standing_height'
                return
            if self.force > .3 or self.brush_clearance() < .06:
                self.failure = 'brush_not_clear_during_transfer'
                return
            waypoint = np.array([self.scene.wall_x-.66, self.target_base[1]])
            command, arrived = self.transfer.command(waypoint-d.qpos[:2], rotation, yaw,
                                                       self.approach.velocity, self.approach.yaw_rate, c.dt)
            if arrived:
                command[:] = 0.
                self.transition('TRANSFER_SETTLE')
            elif elapsed > 45.:
                self.failure = 'transfer_timeout'
        elif self.stage == 'TRANSFER_SETTLE':
            if elapsed > 1.5 and np.linalg.norm(self.approach.velocity) < .045:
                self.approach = ApproachController(min_forward=.12)
                self.transition('APPROACH')
            elif elapsed > 8.:
                self.failure = 'transfer_settling_timeout'
        if self.failure:
            return
        target_tip = None
        start_yz, _ = self.stroke(0.)
        precontact = np.r_[self.scene.wall_x-self.scene.brush_radius-self.precontact_clearance, start_yz]
        if self.stage == 'REACH':
            s = np.clip((t-self.stage_start)/4., 0., 1.)
            s = s*s*(3-2*s)
            self.ready_arm = self.ik.solve(d, precontact, self.ready_arm)
            desired = (1-s)*self.start_arm+s*self.ready_arm
            self.arm_target += np.clip(desired-self.arm_target, -.5*c.dt, .5*c.dt)
            target_tip = precontact
            if t-self.stage_start > 5. and np.linalg.norm(d.site_xpos[self.ik.site]-precontact) < .018:
                self.transition('CONTACT')
            elif t-self.stage_start > 12.:
                self.failure = 'precontact_tracking_timeout'
        if self.stage == 'RETRACT':
            fraction = np.clip(elapsed/2., 0., 1.)
            fraction = fraction*fraction*(3-2*fraction)
            target_tip = (1-fraction)*self.retract_start+fraction*self.retract_target
            desired = self.ik.solve(d, target_tip, self.arm_target)
            self.arm_target += np.clip(desired-self.arm_target, -.5*c.dt, .5*c.dt)
            clearance = self.brush_clearance()
            if elapsed > 2.5 and self.force < .15 and clearance > .045:
                self.contact_clearances.append(dict(station=self.station_index, clearance_m=float(clearance), force_N=self.force))
                self.lower_start = self.arm_target.copy()
                self.transition('STOW')
            elif elapsed > 8.:
                self.failure = 'retraction_timeout'
        elif self.stage == 'STOW':
            fraction = np.clip(elapsed/3., 0., 1.)
            fraction = fraction*fraction*(3-2*fraction)
            self.arm_target = (1-fraction)*self.lower_start+fraction*c.q_default[18:]
            target_tip = d.site_xpos[self.ik.site]  # Gravity compensation during stowing.
            if elapsed > 4. and np.max(abs(d.qpos[self.qadr[18:]]-c.q_default[18:])) < .12 and self.brush_clearance() > .10 and self.force < .15:
                if abs(self.height_command-.78) > .001:
                    self.transition('STAND')
                else:
                    self.activate_station(self.station_index+1)
                    self.transition('TRANSFER')
            elif elapsed > 8.:
                self.failure = 'arm_stow_timeout'
        if self.stage in ('CONTACT', 'PAINT', 'DONE'):
            yz, finished = self.stroke(self.paint_time)
            target_tip = np.r_[self.scene.wall_x-self.scene.brush_radius, yz]
            if self.stage == 'CONTACT':
                if .7 < self.force < 8.:
                    self.stable_time += c.dt
                else:
                    self.stable_time = 0.
                if self.stable_time > .5:
                    self.transition('PAINT')
                elif t-self.stage_start > 20.:
                    self.failure = 'contact_timeout'
            elif self.stage == 'PAINT':
                local_coverage = self.strip_coverage()
                if local_coverage >= 1.:
                    self.finish_strip()
                    if self.stage == 'RETRACT':
                        target_tip = self.retract_start.copy()
                elif self.needs_touchup(local_coverage, finished):
                    self.begin_touchup()
                    if self.failure:
                        return
                    target_tip[1:] = self.touchup[0]
                if self.stage == 'PAINT' and self.can_advance_paint():
                    self.paint_time += c.dt
        if self.stage in ('CONTACT', 'PAINT', 'DONE'):
            desired = self.ik.solve(d, target_tip, self.arm_target)
            self.arm_target += np.clip(desired-self.arm_target, -.5*c.dt, .5*c.dt)
        command = self.task_command(command)
        if self.failure:
            return
        omega, gravity = pelvis_imu(d.qpos[3:7], d.qvel[3:6])
        obs = c.observations(d.qpos[self.qadr], d.qvel[self.dadr], omega, gravity, command, self.height_command, self.last_action, round(t/c.dt))
        action = self.policy(obs)
        arms = c.q_default[13:].copy()
        arms[5:] = self.arm_target
        target = c.targets(action, arms)
        kp, kd = c.kp.copy(), c.kd.copy()
        # Task-specific right-arm tracking; the 13-action learned controller is unchanged.
        kp[18:], kd[18:] = 40., 2.
        forces = []
        for _ in range(10):
            torque = kp*(target-d.qpos[self.qadr])-kd*d.qvel[self.dadr]
            if self.stage in ('CONTACT', 'PAINT', 'DONE', 'RETRACT'):
                mujoco.mj_jacSite(self.model, d, self.ik.jp, self.ik.jr, self.ik.site)
                jac = self.ik.jp[:, self.dadr[18:]]
                velocity = self.ik.jp @ d.qvel
                position_error = target_tip-d.site_xpos[self.ik.site]
                force = 180.*position_error + 16.*(self.tip_velocity()-velocity)
                force[1:] = np.clip(force[1:], -6., 6.)
                if self.stage != 'RETRACT':
                    reference_force = 3.*min(1., (d.time-self.stage_start)/1.) if self.stage == 'CONTACT' else 3.
                    force[0] = np.clip(reference_force + .4*(reference_force-self.brush_force()) - 18.*velocity[0], -2., 5.)
                else:
                    force[0] = np.clip(force[0], -5., 2.)
                null = np.eye(5)-jac.T @ np.linalg.solve(jac@jac.T + 1e-5*np.eye(3), jac)
                torque[18:] = jac.T@force + null@torque[18:] + self.orientation_torque(jac, null)
            if target_tip is not None:
                torque[18:] += d.qfrc_bias[self.dadr[18:]]
            d.ctrl[self.motors] = np.clip(torque, -c.effort, c.effort)
            mujoco.mj_step(self.model, d)
            f = self.brush_force()
            forces.append(f)
            self.max_force = max(self.max_force, f)
            if self.stage in ('CONTACT', 'PAINT'):
                axis = d.site_xmat[self.ik.site].reshape(3, 3)[:, 1]
                self.coverage.touch(d.site_xpos[self.ik.site], axis, f)
        self.last_action = action
        self.raw_force = float(np.mean(forces))
        self.force += .2*(self.raw_force-self.force)
        _, gravity = pelvis_imu(d.qpos[3:7], d.qvel[3:6])
        tilt = float(np.arccos(np.clip(-gravity[2], -1., 1.)))
        self.rows.append([d.time, *d.qpos[:3], yaw, tilt, self.raw_force, self.force,
                          self.coverage.fraction, *d.site_xpos[self.ik.site], *command])
        if not np.isfinite(d.qpos).all() or tilt > np.pi/3 or d.qpos[2] < .4:
            self.failure = 'fall_or_nonfinite_state'
        self.stage_trace.append(self.stage)
        self.station_trace.append(self.station_index)
        self.height_trace.append(self.height_command)
        self.qpos_trace.append(d.qpos.copy())
        self.action_trace.append(action.copy())
        self.observation_trace.append(obs.copy())
        arm_q = d.qpos[self.qadr[18:]]
        margin = np.minimum(arm_q-c.lower[18:], c.upper[18:]-arm_q)
        if margin.min() < .35:
            self.failure = 'arm_joint_margin_below_20deg'
        if max(forces) > 10.:
            self.failure = 'brush_force_exceeded_10N'

    def result(self):
        rows = np.array(self.rows)
        arm_q = np.asarray(self.qpos_trace)[:, self.qadr[18:]] if self.qpos_trace else np.empty((0, 5))
        margins = np.minimum(arm_q-self.contract.lower[18:], self.contract.upper[18:]-arm_q)
        arm_metrics = dict(joint_names=self.contract.data['joint_names'][18:],
                           min_joint_margin_deg=np.rad2deg(margins.min(0)).tolist(),
                           joint_min_deg=np.rad2deg(arm_q.min(0)).tolist(),
                           joint_max_deg=np.rad2deg(arm_q.max(0)).tolist()) if len(arm_q) else None
        return dict(success=self.stage == 'DONE' and self.failure is None, stage=self.stage,
                    failure=self.failure, simulation_seconds=self.data.time,
                    coverage=self.coverage.fraction, max_contact_force_N=self.max_force,
                    max_tilt_deg=float(np.rad2deg(rows[:, 5].max())) if len(rows) else 0.,
                    checkpoint_sha256=self.contract.data['checkpoint_sha256'],
                    policy_sha256=self.contract.data['policy_sha256'],
                    backend=f'MuJoCo {mujoco.__version__} mj_step', events=self.events,
                    robot_dofs=23, policy_actions=13, fixed_base=False,
                    patch_size_m=[self.scene.patch_width, self.scene.patch_height], patch_center_xyz=[self.scene.wall_x, self.scene.patch_y, self.scene.patch_z],
                    brush_mass_kg=.04+self.scene.brush_mass,
                    roller_total_width_m=2*(self.scene.brush_halfwidth+self.scene.brush_radius), roller_diameter_m=2*self.scene.brush_radius, force_target_N=3., force_limit_N=10.,
                    coverage_resolution_m=.002, standoff_plan=self.standoff_plan, parking_checks=self.parking_checks,
                    parking_state=self.parking_state, arm_metrics=arm_metrics,
                    stations=[dict(index=i, patch_center_y=p['scene'].patch_y, patch_width=p['scene'].patch_width,
                                   base_y=p['base_y'], distance_m=p['plan']['distance_m'],
                                   patch_center_z=p['scene'].patch_z, patch_height=p['scene'].patch_height, height_command_m=p['height'],
                                   workspace_validation={k:v for k,v in p['plan'].items() if k!='candidates'}) for i,p in enumerate(self.stations)],
                    completed_stations=self.completed_stations, single_station_check=self.single_station_check,
                    contact_clearances=self.contact_clearances, height_adjustments=self.height_adjustments,
                    height_command_range_m=[float(min(self.height_trace)), float(max(self.height_trace))] if self.height_trace else None,
                    actual_base_height_range_m=[float(rows[:,3].min()), float(rows[:,3].max())] if len(rows) else None,
                    height_profiles={str(h):dict(base_z=p['base_z'], drift_xy=p['drift_xy'].tolist()) for h,p in self.height_profiles.items()},
                    station_count=len(self.stations),
                    lateral_station_count=len({round(p['base_y'], 6) for p in self.stations}),
                    working_height_count=len({p['height'] for p in self.stations}),
                    reposition_count=sum(e['stage']=='TRANSFER' for e in self.events),
                    base_lateral_span_m=float(np.ptp(rows[:,2])) if len(rows) else 0.,
                    trace_columns=['time', 'base_x', 'base_y', 'base_z', 'yaw', 'tilt',
                                   'contact_force', 'filtered_force', 'coverage',
                                   'brush_x', 'brush_y', 'brush_z', 'command_vx', 'command_vy', 'command_yaw'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=ROOT/'artifacts/deploy/22000')
    parser.add_argument('--mjcf', type=Path, default=ROOT/'assets/g1/g1_23dof_rev_1_0.xml')
    parser.add_argument('--mode', choices=['continuous', 'tiled'], default='continuous')
    parser.add_argument('--duration', type=float, default=1200.)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/wall_paint')
    parser.add_argument('--record', action='store_true', help='Write both reference-style MP4 presentations')
    parser.add_argument('--viewer', action='store_true', help='Open an interactive MuJoCo viewer at real time')
    parser.add_argument('--video-speed', type=float, default=2., help='Simulation seconds per video second')
    parser.add_argument('--patch-width', type=float, default=.60, help='Paint region width in metres')
    parser.add_argument('--patch-height', type=float, default=.48, help='Paint region height in metres')
    parser.add_argument('--patch-y', type=float, default=-.32, help='Region centre along the wall')
    parser.add_argument('--patch-z', type=float, default=.94, help='Region centre above the floor')
    args = parser.parse_args()
    if not np.isfinite([args.duration, args.video_speed]).all() or args.duration <= 0 or args.video_speed < .5:
        parser.error('Duration must be positive; video speed must be at least 0.5 (25 fps / 50 Hz)')
    scene = WallScene(args.patch_width, args.patch_height, args.patch_y, args.patch_z)
    if args.mode == 'continuous':
        from .wall_continuous import ContinuousPaintingDemo
        scene = WallScene(args.patch_width, args.patch_height, args.patch_y, args.patch_z,
                          brush_radius=.02, brush_halfwidth=.08, brush_mass=.18)
        demo = ContinuousPaintingDemo(args.bundle, args.mjcf, scene=scene)
    else:
        demo = PaintingDemo(args.bundle, args.mjcf, scene=scene)
    recorder = None
    if args.record:
        from .wall_paint_video import VideoRecorder
        recorder = VideoRecorder(demo, args.output, speed=args.video_speed)
    if args.viewer:
        from mujoco import viewer as mj_viewer
        from .wall_paint_video import paint_geoms
        viewer_context = mj_viewer.launch_passive(demo.model, demo.data)
    else:
        viewer_context = nullcontext(None)
    start = time.monotonic()
    try:
        with viewer_context as viewer:
            if viewer:
                viewer.cam.lookat[:] = [.8, -.16, .86]
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = max(2.55, 2.4+demo.scene.patch_width*.5), 35., -13.
                viewer.opt.geomgroup[0] = 0
                viewer.opt.sitegroup[:] = 0
            for _ in range(round(args.duration/.02)):
                frame_start = time.monotonic()
                demo.step()
                if recorder and demo.data.time >= recorder.frame_count*args.video_speed/recorder.fps:
                    recorder.render()
                if viewer:
                    if not viewer.is_running():
                        demo.failure = 'viewer_closed'
                        break
                    with viewer.lock():
                        viewer.user_scn.ngeom = 0
                        paint_geoms(viewer.user_scn, demo.coverage, demo.active_patch if len(demo.stations)>1 else None)
                    viewer.sync()
                    time.sleep(max(0., .02-(time.monotonic()-frame_start)))
                if demo.failure or (demo.stage == 'DONE' and demo.data.time-demo.stage_start > 3.):
                    break
    finally:
        if recorder:
            recorder.close()
    if demo.stage != 'DONE' and demo.failure is None:
        demo.failure = 'duration_limit_before_completion'
    args.output.mkdir(parents=True, exist_ok=True)
    result = demo.result()
    result['runtime_seconds'] = time.monotonic()-start
    if recorder:
        result['video_frames'] = recorder.frame_count
        result['video_fps'] = recorder.fps
        result['video_speed'] = recorder.speed
    (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    np.savez_compressed(args.output/'trace.npz', rows=demo.rows, coverage=demo.coverage.mask,
                        qpos=demo.qpos_trace, actions=demo.action_trace, observations=demo.observation_trace,
                        stages=demo.stage_trace, station_indices=demo.station_trace, height_commands=demo.height_trace,
                        task_trace=getattr(demo,'tracking_trace',[]))
    print(json.dumps({k: result[k] for k in ('success', 'failure', 'stage', 'simulation_seconds', 'coverage', 'max_contact_force_N')}, indent=2))
    return 0 if result['success'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
