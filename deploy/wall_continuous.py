"""Continuous top-to-bottom roller strokes coordinated with the height-conditioned actor."""
import mujoco
import numpy as np
from scipy.optimize import least_squares

from .wall_paint import PaintingDemo, WallScene, ArmIK


class RollerIK(ArmIK):
    """Five arm DOFs control tip position and the roller axis, leaving roll free."""
    def __init__(self, *args):
        super().__init__(*args)
        self.upper[4] = min(self.upper[4]+.15, args[-1].upper[22]-.45)

    def solve(self, data, target, seed, *, iterations=30):
        self.data.qpos[:] = data.qpos
        def residual(q):
            self.data.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.model, self.data)
            rotation = self.data.site_xmat[self.site].reshape(3, 3)
            return np.r_[self.data.site_xpos[self.site]-target,
                         .16*(rotation[:, 1]-[0., 1., 0.])]
        fit = least_squares(residual, np.clip(seed, self.lower+1e-6, self.upper-1e-6),
                            bounds=(self.lower, self.upper), max_nfev=iterations,
                            ftol=1e-6, xtol=1e-6, gtol=1e-6)
        self.data.qpos[self.qadr] = fit.x
        mujoco.mj_forward(self.model, self.data)
        return fit.x


class ContinuousPaintingDemo(PaintingDemo):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ik = RollerIK(self.model, self.qadr, self.dadr, self.contract)
        self.precontact_clearance = .10
        self.coverage.require_wall_intersection = True
        self.stroke_speed = .025
        self.bottom_height = .50
        self.path_checks = []
        self.tracking_trace = []
        self.contact_lost_time = 0.
        self.tracking_hold_time = 0.
        self.clock_before_step = 0.

    def stroke(self, elapsed):
        patch = self.active_patch
        top, bottom = patch.patch_z+patch.patch_height/2+.006, patch.patch_z-patch.patch_height/2-.006
        z = max(bottom, top-elapsed*self.stroke_speed)
        return np.array([patch.patch_y, z]), elapsed*self.stroke_speed > top-bottom+ .02

    def height_for_stroke(self, elapsed):
        progress = np.clip(elapsed*self.stroke_speed/(self.scene.patch_height+.012), 0., 1.)
        return .78+progress*(self.bottom_height-.78)

    def profile_pose(self, height):
        keys = sorted(self.height_profiles)
        pose = np.array([np.interp(height, keys, [self.height_profiles[h]['qpos'][j] for h in keys])
                         for j in range(self.model.nq)])
        pose[3:7] /= np.linalg.norm(pose[3:7])
        return pose

    def check_path(self, start_pose, center_y, *, offsets=(0.,)):
        scratch = mujoco.MjData(self.model)
        nominal = self.height_profiles[.78]['qpos']
        samples, errors, angles, margins, sigmas = [], [], [], [], []
        for dx in offsets:
            q = self.ik.preferred.copy()
            for f in np.linspace(0., 1., 17):
                h = .78+f*(self.bottom_height-.78)
                scratch.qpos[:] = self.profile_pose(h)
                scratch.qpos[:3] += start_pose[:3]-nominal[:3]
                scratch.qpos[0] += dx
                scratch.qpos[3:7] += start_pose[3:7]-nominal[3:7]
                scratch.qpos[3:7] /= np.linalg.norm(scratch.qpos[3:7])
                scratch.qpos[self.qadr[12]] += start_pose[self.qadr[12]]-nominal[self.qadr[12]]
                z = self.scene.patch_z+self.scene.patch_height/2+.006-f*(self.scene.patch_height+.012)
                point = np.array([self.scene.wall_x-self.scene.brush_radius, center_y, z])
                q = self.ik.solve(scratch, point, q, iterations=65)
                errors.append(float(np.linalg.norm(self.ik.data.site_xpos[self.ik.site]-point)))
                axis = self.ik.data.site_xmat[self.ik.site].reshape(3,3)[:,1]
                angles.append(float(np.arccos(np.clip(axis[1],-1.,1.))))
                margins.append(float(np.minimum(q-self.contract.lower[18:],self.contract.upper[18:]-q).min()))
                mujoco.mj_jacSite(self.model,self.ik.data,self.ik.jp,self.ik.jr,self.ik.site)
                sigmas.append(float(np.linalg.svd(self.ik.jp[:,self.ik.dadr],compute_uv=False)[-1]))
                samples.append(q.copy())
        feasible = max(errors)<.005 and max(angles)<np.deg2rad(.5) and min(sigmas)>.025 and min(margins)>=.35
        score = max(errors)*30+max(angles)+.1*np.mean((np.asarray(samples)-self.ik.preferred)**2)
        return dict(feasible=bool(feasible), score=float(score), samples=len(errors),
                    max_position_error_m=max(errors), max_roller_axis_angle_deg=float(np.rad2deg(max(angles))),
                    min_joint_margin_deg=float(np.rad2deg(min(margins))), min_jacobian_singular_value=min(sigmas))

    def plan_stations(self):
        self.calibrate_heights()
        # Leave overlap for axis tilt and tracking error; positive world Y is left
        # for a robot facing the wall along positive X.
        width = min(.12, self.scene.patch_width)
        count = max(1,int(np.ceil((self.scene.patch_width-.02)/(width-.02))))
        centers = np.linspace(self.scene.patch_y+self.scene.patch_width/2-width/2,
                              self.scene.patch_y-self.scene.patch_width/2+width/2, count)
        candidates = []
        for lateral in (.26,.29,.32):
            for gap in np.arange(.42,.601,.02):
                pose = self.height_profiles[.78]['qpos'].copy()
                pose[:2] = [self.scene.wall_x-gap, self.scene.patch_y+lateral]
                check = self.check_path(pose,self.scene.patch_y,offsets=(-.015,0.,.015))
                candidates.append(dict(distance_m=round(float(gap),3),lateral_offset_m=lateral,
                                       base_position_allowance_m=.025,**check))
        valid = [c for c in candidates if c['feasible']]
        if not valid:
            raise ValueError('No continuous stroke/height path satisfies arm and roller-axis limits')
        plan = dict(**min(valid,key=lambda c:c['score']),candidates=candidates)
        print(f"Continuous stroke: {count} columns, starting gap {plan['distance_m']:.3f} m",flush=True)
        self.stations = [dict(scene=WallScene(width,self.scene.patch_height,float(y),self.scene.patch_z,
                                            brush_radius=self.scene.brush_radius,brush_halfwidth=self.scene.brush_halfwidth,
                                            brush_mass=self.scene.brush_mass),
                              base_y=float(y+plan['lateral_offset_m']),height=.78,plan=plan) for y in centers]
        self.activate_station(0)

    def prepare_reach(self):
        self.parking_checks = self.check_path(self.data.qpos,self.active_patch.patch_y,offsets=(-.01,0.,.01))
        if not self.parking_checks['feasible']:
            self.failure = 'parked_continuous_path_not_reachable'
            return
        yz,_ = self.stroke(0.)
        target = np.r_[self.scene.wall_x-self.scene.brush_radius-self.precontact_clearance,yz]
        self.ready_arm = self.ik.solve(self.data,target,self.ik.preferred,iterations=80)
        self.start_arm = self.arm_target.copy()
        self.parking_state = dict(distance_m=float(self.scene.wall_x-self.data.qpos[0]),
                                  base_position=self.data.qpos[:3].tolist())
        self.path_checks.append(self.parking_checks.copy())
        self.transition('REACH')

    def can_advance_paint(self):
        target,_ = self.stroke(self.paint_time)
        axis = self.data.site_xmat[self.ik.site].reshape(3,3)[:,1]
        keys = sorted(self.height_profiles)
        expected_z = np.interp(self.height_command,keys,[self.height_profiles[h]['base_z'] for h in keys])
        return (super().can_advance_paint()
                and np.linalg.norm(self.data.site_xpos[self.ik.site][1:]-target)<.012
                and abs(self.data.qpos[2]-expected_z)<.025
                and abs(axis[0])<.008 and axis[1]>.999)

    def task_command(self, command):
        if self.stage == 'PAINT':
            target = self.height_for_stroke(self.paint_time)
            self.height_command += float(np.clip(target-self.height_command,-.03*self.contract.dt,.03*self.contract.dt))
            self.contact_lost_time = self.contact_lost_time+self.contract.dt if self.force<.5 else 0.
            if self.contact_lost_time>4.:
                self.failure = 'continuous_contact_lost'
            self.tracking_hold_time = self.tracking_hold_time+self.contract.dt if self.paint_time<=self.clock_before_step else 0.
            if self.tracking_hold_time>4. and self.contact_lost_time<=4.:
                self.failure = 'continuous_tracking_timeout'
        return command

    def tip_velocity(self):
        if self.stage=='PAINT' and self.paint_time>self.clock_before_step and self.paint_time*self.stroke_speed<self.scene.patch_height+.012:
            return np.array([0.,0.,-self.stroke_speed])
        return np.zeros(3)

    def orientation_torque(self, jac, null):
        axis=self.data.site_xmat[self.ik.site].reshape(3,3)[:,1]
        omega=self.ik.jr@self.data.qvel
        moment=8.*np.cross(axis,[0.,1.,0.])-.4*omega
        return null@self.ik.jr[:,self.dadr[18:]].T@moment

    def needs_touchup(self, local_coverage, finished):
        return finished

    def begin_touchup(self):
        self.failure='column_incomplete_after_downstroke'

    def step(self):
        previous = len(self.rows)
        self.clock_before_step = self.paint_time
        super().step()
        if len(self.rows)>previous:
            yz,_=self.stroke(self.paint_time)
            self.tracking_trace.append([self.data.time,*yz,self.height_command,
                                       float(np.linalg.norm(self.data.site_xpos[self.ik.site][1:]-yz))])

    def result(self):
        result=super().result()
        trace=np.asarray(self.tracking_trace)
        painting=np.asarray(self.stage_trace)=='PAINT'
        result['painting_tip_tracking_error_m'] = dict(mean=float(trace[painting,4].mean()),max=float(trace[painting,4].max())) if painting.any() else None
        result['coverage_method'] = 'Measured brush-wall contact force > 0.3 N and capsule/wall-plane intersection on 2 mm cells'
        result['task_trace_columns'] = ['time','target_y','target_z','height_command','tangential_error_m']
        result.update(mode='continuous',stroke_speed_m_s=self.stroke_speed,
                      path_checks=self.path_checks,start_corner='upper-left facing +X (positive Y)',
                      height_changes_while_in_contact=True)
        return result
