"""Painting coverage and optional integration checks with the released policy."""
import unittest

import mujoco
import numpy as np

from deploy.common import ROOT
from deploy.wall_paint import PaintCoverage, PaintingDemo, WallScene
from deploy.wall_planning import ApproachController, StandoffPlanner


class CoverageTests(unittest.TestCase):
    def test_no_paint_without_contact_or_outside_patch(self):
        scene = WallScene()
        coverage = PaintCoverage(scene)
        center = np.array([scene.wall_x, scene.patch_y, scene.patch_z])
        coverage.touch(center, np.array([0., 1., 0.]), 0.)
        self.assertEqual(coverage.fraction, 0.)
        coverage.touch(center+[0., 1., 0.], np.array([0., 1., 0.]), 3.)
        self.assertEqual(coverage.fraction, 0.)
        coverage.touch(center, np.array([0., 1., 0.]), 3.)
        # The contact footprint is a 5 cm segment swept by a 1.4 cm radius.
        expected_area = 2*scene.brush_radius*.05 + np.pi*scene.brush_radius**2
        self.assertAlmostEqual(coverage.fraction*.04, expected_area, delta=.0001)
        once = coverage.mask.copy()
        coverage.touch(center, np.array([0., 1., 0.]), 3.)
        np.testing.assert_equal(coverage.mask, once)  # No double counting.

    def test_contact_raster_covers_patch(self):
        scene = WallScene()
        coverage = PaintCoverage(scene)
        for y in np.linspace(scene.patch_y-.09, scene.patch_y+.09, 8):
            for z in np.linspace(scene.patch_z-.10, scene.patch_z+.10, 110):
                coverage.touch([scene.wall_x, y, z], np.array([0., 1., 0.]), 3.)
        self.assertEqual(coverage.fraction, 1.)


class ApproachTests(unittest.TestCase):
    def test_brakes_before_target_and_zeroes_command(self):
        controller = ApproachController()
        controller.velocity[:] = [.2, 0.]
        controller.previous[:] = [.2, .02, .05]
        command, brake = controller.command(np.array([.07, .01]), np.eye(3), .02, .02)
        self.assertTrue(brake)
        np.testing.assert_equal(command, np.zeros(3))

    def test_no_integrator_driven_reverse_near_target(self):
        controller = ApproachController()
        for _ in range(500):
            controller.command(np.array([1., 0.]), np.eye(3), 0., .02)
        command, brake = controller.command(np.array([-.01, 0.]), np.eye(3), 0., .02)
        self.assertTrue(brake)
        np.testing.assert_equal(command, np.zeros(3))


@unittest.skipUnless((ROOT/'artifacts/deploy/22000/policy.pt').is_file() and
                     (ROOT/'assets/g1/g1_23dof_rev_1_0.xml').is_file(),
                     'Download assets and export checkpoint 22000 to run physics integration')
class PaintingPhysicsTests(unittest.TestCase):
    def test_released_policy_completes_physical_painting(self):
        demo = PaintingDemo(ROOT/'artifacts/deploy/22000', ROOT/'assets/g1/g1_23dof_rev_1_0.xml')
        self.assertEqual((demo.model.nq, demo.model.nv, demo.model.nu), (30, 29, 23))
        self.assertEqual(demo.model.jnt_type[0], mujoco.mjtJoint.mjJNT_FREE)
        # IK can change its scratch pose, but never teleports the dynamic robot.
        before = demo.data.qpos.copy()
        demo.ik.solve(demo.data, np.array([1.18, -.32, 1.06]), demo.arm_target)
        np.testing.assert_equal(demo.data.qpos, before)
        for _ in range(6000):
            demo.step()
            if demo.failure or (demo.stage == 'DONE' and demo.data.time-demo.stage_start > 3.):
                break
        self.assertIsNone(demo.failure)
        self.assertEqual(demo.stage, 'DONE')
        self.assertEqual(demo.coverage.fraction, 1.)
        self.assertLess(demo.max_force, 10.)
        self.assertGreater(demo.data.qpos[0], .6)
        rows = np.asarray(demo.rows)
        self.assertGreater(rows[:, 3].min(), .70)
        self.assertLess(np.rad2deg(rows[:, 5].max()), 20.)
        paint_start = next(e['time'] for e in demo.events if e['stage'] == 'PAINT')
        paint_force = rows[rows[:, 0] > paint_start, 6]
        self.assertAlmostEqual(float(paint_force.mean()), 3., delta=.4)
        self.assertTrue(np.all(demo.data.xfrc_applied == 0.))
        plan = demo.standoff_plan
        self.assertTrue(plan['feasible'])
        self.assertEqual(plan['samples'], 75)
        self.assertAlmostEqual(plan['score'], min(c['score'] for c in plan['candidates'] if c['feasible']))
        self.assertTrue(demo.parking_checks['feasible'])
        self.assertLess(demo.parking_state['filtered_speed_m_s'], .045)
        settle = next(e['time'] for e in demo.events if e['stage'] == 'SETTLE')
        approach = next(e['time'] for e in demo.events if e['stage'] == 'APPROACH')
        self.assertLess(settle-approach, 7.)
        np.testing.assert_equal(rows[rows[:, 0] > settle+.021, 12:15], 0.)
        arm_q = np.asarray(demo.qpos_trace)[:, demo.qadr[18:]]
        margin = np.minimum(arm_q-demo.contract.lower[18:], demo.contract.upper[18:]-arm_q)
        self.assertGreater(float(margin.min()), np.deg2rad(30))
        painting = rows[:, 0] > paint_start
        self.assertLess(float(np.abs(arm_q[painting, 2]).max()), np.deg2rad(80))
        self.assertLess(float(np.abs(arm_q[painting, 4]).max()), np.deg2rad(85))
        # Recorded actions must actually be the released actor's predictions.
        for i in range(0, len(demo.action_trace), 200):
            np.testing.assert_allclose(demo.action_trace[i], demo.policy(demo.observation_trace[i]), atol=1e-7)


    def test_patch_geometry_changes_plan_and_rejects_unreachable_patch(self):
        demo = PaintingDemo(ROOT/'artifacts/deploy/22000', ROOT/'assets/g1/g1_23dof_rev_1_0.xml')
        for _ in range(150):
            demo.step()
        before = demo.data.qpos.copy()
        nominal = demo.planner.plan(demo.data)
        smaller = StandoffPlanner(demo.model, demo.ik, WallScene(.16, .16), demo.contract).plan(demo.data)
        self.assertNotEqual(nominal['distance_m'], smaller['distance_m'])
        unreachable = StandoffPlanner(demo.model, demo.ik, WallScene(patch_z=1.65), demo.contract)
        with self.assertRaisesRegex(ValueError, 'No safe standing distance'):
            unreachable.plan(demo.data)
        np.testing.assert_equal(demo.data.qpos, before)

    def test_joint_margin_guard_stops_before_physics(self):
        demo = PaintingDemo(ROOT/'artifacts/deploy/22000', ROOT/'assets/g1/g1_23dof_rev_1_0.xml')
        demo.data.qpos[demo.qadr[22]] = demo.contract.upper[22]-.1
        demo.step()
        self.assertEqual(demo.failure, 'arm_joint_margin_below_20deg')
        self.assertEqual(demo.data.time, 0.)


    def test_wide_patch_requires_real_repositioning_and_preserves_coverage(self):
        demo = PaintingDemo(ROOT/'artifacts/deploy/22000', ROOT/'assets/g1/g1_23dof_rev_1_0.xml',
                            scene=WallScene(patch_width=.60))
        for _ in range(21000):
            demo.step()
            if demo.failure or (demo.stage == 'DONE' and demo.data.time-demo.stage_start > 3.):
                break
        self.assertIsNone(demo.failure)
        self.assertEqual(demo.stage, 'DONE')
        self.assertEqual(demo.coverage.fraction, 1.)
        self.assertFalse(demo.single_station_check['feasible'])
        self.assertGreaterEqual(len(demo.single_station_check['candidates']), 40)
        self.assertEqual(len(demo.completed_stations), 3)
        self.assertEqual(len(demo.contact_clearances), 2)
        self.assertTrue(all(c['local_coverage'] == 1. for c in demo.completed_stations))
        self.assertLess(demo.completed_stations[0]['global_coverage'], .6)
        for station in demo.completed_stations:
            self.assertTrue(station['checks']['feasible'])
            self.assertTrue(station['checks']['within_planned_distance'])
        rows = np.asarray(demo.rows)
        stages = np.asarray(demo.stage_trace)
        shifting = stages == 'TRANSFER'
        self.assertGreater(float(np.ptp(rows[:, 2])), .35)
        self.assertGreater(float(rows[shifting, 13].max()), .10)
        self.assertLess(float(rows[shifting, 13].min()), -.10)
        # Actual motion is continuous, and the brush has no wall contact while moving.
        self.assertLess(float(np.linalg.norm(np.diff(rows[:, 1:3], axis=0), axis=1).max()), .02)
        self.assertLess(float(rows[shifting, 6].max()), .15)
        self.assertTrue(np.all(np.diff(rows[:, 8]) >= 0.))
        for index in (1, 2):
            subset = shifting & (np.asarray(demo.station_trace) == index)
            self.assertEqual(float(np.ptp(rows[subset, 8])), 0.)
        # The same released policy drives every locomotion stage, including both side steps.
        for i in np.flatnonzero(shifting)[::20]:
            np.testing.assert_allclose(demo.action_trace[i], demo.policy(demo.observation_trace[i]), atol=1e-7)
        arm_q = np.asarray(demo.qpos_trace)[:, demo.qadr[18:]]
        margin = np.minimum(arm_q-demo.contract.lower[18:], demo.contract.upper[18:]-arm_q)
        self.assertGreater(float(margin.min()), np.deg2rad(30))
        self.assertLess(demo.max_force, 10.)
        self.assertTrue(np.all(demo.data.xfrc_applied == 0.))
        self.assertGreater(rows[:, 3].min(), .70)

    def test_tall_wide_patch_uses_squats_stands_and_lateral_motion(self):
        demo = PaintingDemo(ROOT/'artifacts/deploy/22000', ROOT/'assets/g1/g1_23dof_rev_1_0.xml',
                            scene=WallScene(.60, .48, patch_z=.94))
        for _ in range(60000):
            demo.step()
            if demo.failure or (demo.stage == 'DONE' and demo.data.time-demo.stage_start > 3.):
                break
        self.assertIsNone(demo.failure)
        self.assertEqual(demo.stage, 'DONE')
        self.assertEqual(demo.coverage.fraction, 1.)
        self.assertEqual(len(demo.completed_stations), 9)
        self.assertFalse(demo.single_station_check['feasible'])
        self.assertEqual(len(demo.single_station_check['candidates']), 160)
        self.assertTrue(all(p['checks']['feasible'] and p['local_coverage'] == 1.
                            for p in demo.completed_stations))
        rows, heights = np.asarray(demo.rows), np.asarray(demo.height_trace)
        stages = np.asarray(demo.stage_trace)
        adjusting = np.isin(stages, ['HEIGHT_ADJUST', 'STAND'])
        moving = np.isin(stages, ['TRANSFER', 'APPROACH'])
        painting = stages == 'PAINT'
        self.assertIn('STAND', stages)
        self.assertIn('HEIGHT_ADJUST', stages)
        self.assertLessEqual(heights.min(), .50)
        self.assertLessEqual(heights.max(), .78)
        self.assertLessEqual(np.abs(np.diff(heights)).max(), .00060001)
        self.assertGreater(np.ptp(rows[painting, 3]), .23)
        self.assertGreater(np.ptp(rows[:, 2]), .35)
        self.assertLess(np.abs(np.diff(rows[:, 3])).max(), .02)
        np.testing.assert_equal(rows[adjusting, 12:15], 0.)
        np.testing.assert_allclose(heights[moving], .78)
        self.assertLess(rows[adjusting, 6].max(), .15)
        self.assertLess(rows[stages == 'TRANSFER', 6].max(), .15)
        self.assertTrue(np.all(np.diff(rows[:, 8]) >= 0.))
        self.assertLess(demo.max_force, 10.)
        self.assertGreater(rows[:, 3].min(), .45)
        self.assertLess(np.rad2deg(rows[:, 5].max()), 30.)
        self.assertTrue(np.all(demo.data.xfrc_applied == 0.))
        observations = np.asarray(demo.observation_trace)
        np.testing.assert_allclose(observations[:, -1], heights, atol=3e-8)
        for i in np.flatnonzero(adjusting | painting)[::200]:
            np.testing.assert_allclose(demo.action_trace[i], demo.policy(observations[i]), atol=1e-7)
        arm_q = np.asarray(demo.qpos_trace)[:, demo.qadr[18:]]
        margin = np.minimum(arm_q-demo.contract.lower[18:], demo.contract.upper[18:]-arm_q)
        self.assertGreater(margin.min(), .35)

    def test_lowered_small_patch_requests_squat_without_extra_tiles(self):
        demo = PaintingDemo(ROOT/'artifacts/deploy/22000', ROOT/'assets/g1/g1_23dof_rev_1_0.xml',
                            scene=WallScene(.20, .20, patch_z=.80))
        for _ in range(7000):
            demo.step()
            if demo.failure or demo.stage == 'DONE':
                break
        self.assertIsNone(demo.failure)
        self.assertEqual(demo.stage, 'DONE')
        self.assertEqual(demo.coverage.fraction, 1.)
        self.assertEqual(len(demo.stations), 1)
        self.assertEqual(demo.height_target, .50)
        self.assertLess(demo.data.qpos[2], .52)
        self.assertTrue(demo.parking_checks['feasible'])
        self.assertLess(demo.max_force, 10.)

    def test_tile_coverage_and_touchup_respect_vertical_bounds(self):
        demo = PaintingDemo(ROOT/'artifacts/deploy/22000', ROOT/'assets/g1/g1_23dof_rev_1_0.xml',
                            scene=WallScene(.20, .48, patch_z=.92))
        demo.active_patch = WallScene(.20, .20, patch_z=1.06)
        region = demo.tile_mask()
        self.assertGreater(region.sum(), 0)
        self.assertLess(region.sum(), demo.coverage.mask.size)
        demo.coverage.mask[region] = True
        self.assertEqual(demo.strip_coverage(), 1.)
        self.assertLess(demo.coverage.fraction, .5)
        # A missing cell in the lower tile must not be selected for upper-tile touchup.
        demo.coverage.mask[-1, 0] = False
        demo.begin_touchup()
        self.assertGreater(demo.touchup[1][1], .96)

    def test_height_adjustment_refuses_wall_contact_and_crouched_walking(self):
        demo = PaintingDemo(ROOT/'artifacts/deploy/22000', ROOT/'assets/g1/g1_23dof_rev_1_0.xml')
        demo.stage = 'HEIGHT_ADJUST'
        demo.height_target = .50
        demo.force = 1.
        before = demo.data.qpos.copy()
        demo.step()
        self.assertEqual(demo.failure, 'brush_not_clear_during_height_change')
        self.assertEqual(demo.height_command, .78)
        np.testing.assert_equal(demo.data.qpos, before)
        demo.failure = None
        demo.force = 0.
        demo.stage = 'TRANSFER'
        demo.height_command = .50
        demo.step()
        self.assertEqual(demo.failure, 'transfer_requires_standing_height')
        np.testing.assert_equal(demo.data.qpos, before)

    def test_transfer_refuses_brush_near_wall(self):
        demo = PaintingDemo(ROOT/'artifacts/deploy/22000', ROOT/'assets/g1/g1_23dof_rev_1_0.xml')
        demo.stage = 'TRANSFER'
        demo.force = 1.
        demo.step()
        self.assertEqual(demo.failure, 'brush_not_clear_during_transfer')
        self.assertEqual(demo.data.time, 0.)


if __name__ == '__main__':
    unittest.main()
