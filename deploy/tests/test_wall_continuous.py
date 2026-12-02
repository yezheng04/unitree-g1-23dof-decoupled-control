"""Physical tests for the wider roller and continuous contact squatting."""
import unittest
import mujoco
import numpy as np
from deploy.common import ROOT
from deploy.wall_paint import WallScene, PaintCoverage
from deploy.wall_continuous import ContinuousPaintingDemo


def scene():
    return WallScene(.60,.48,patch_z=.94,brush_radius=.02,brush_halfwidth=.08,brush_mass=.18)


class RollerCoverageTests(unittest.TestCase):
    def test_force_alone_does_not_paint_a_roller_clear_of_the_wall(self):
        s=scene();c=PaintCoverage(s);c.require_wall_intersection=True
        c.touch([s.wall_x-.025,s.patch_y,s.patch_z],np.array([0.,1.,0.]),3.)
        self.assertEqual(c.fraction,0.)
        c.touch([s.wall_x-.018,s.patch_y,s.patch_z],np.array([0.,1.,0.]),0.)
        self.assertEqual(c.fraction,0.)
        c.touch([s.wall_x-.018,s.patch_y,s.patch_z],np.array([0.,1.,0.]),3.)
        self.assertGreater(c.fraction,0.)

    def test_tilted_roller_does_not_color_its_noncontacting_end(self):
        s=scene();c=PaintCoverage(s);c.require_wall_intersection=True
        c.touch([s.wall_x-.018,s.patch_y,s.patch_z],np.array([.3,np.sqrt(.91),0.]),3.)
        self.assertFalse(c.mask[c.yy<s.patch_y-.04].any())
        self.assertTrue(c.mask[c.yy>s.patch_y+.04].any())


@unittest.skipUnless((ROOT/'artifacts/deploy/22000/policy.pt').is_file() and
                     (ROOT/'assets/g1/g1_23dof_rev_1_0.xml').is_file(), 'Download assets to run physics')
class ContinuousPhysicsTests(unittest.TestCase):
    def make_demo(self):
        return ContinuousPaintingDemo(ROOT/'artifacts/deploy/22000',ROOT/'assets/g1/g1_23dof_rev_1_0.xml',scene=scene())

    def test_capsule_geometry_and_paused_contact_loss(self):
        p=self.make_demo()
        self.assertAlmostEqual(p.model.geom_size[p.brush_id,0],.02)
        self.assertAlmostEqual(p.model.geom_size[p.brush_id,1],.08)
        self.assertAlmostEqual(2*sum(p.model.geom_size[p.brush_id,:2]),.20)
        p.stage='PAINT';p.paint_time=5.;p.clock_before_step=5.
        p.height_command=p.height_for_stroke(5.)
        before=p.data.qpos.copy();height=p.height_command
        for _ in range(202):
            p.task_command(np.zeros(3))
        self.assertEqual(p.failure,'continuous_contact_lost')
        self.assertEqual(p.height_command,height)
        self.assertEqual(p.paint_time,5.)
        np.testing.assert_equal(p.tip_velocity(),0.)
        np.testing.assert_equal(p.data.qpos,before)

    def test_complete_columns_squat_in_contact_then_stand_to_reposition(self):
        p=self.make_demo()
        for _ in range(20000):
            p.step()
            if p.failure or (p.stage=='DONE' and p.data.time-p.stage_start>3.):
                break
        self.assertIsNone(p.failure)
        self.assertEqual(p.stage,'DONE')
        self.assertEqual(p.coverage.fraction,1.)
        self.assertTrue(p.coverage.require_wall_intersection)
        self.assertEqual(len(p.completed_stations),6)
        self.assertLess(p.data.time,360.)
        centers=[q['scene'].patch_y for q in p.stations]
        self.assertTrue(np.all(np.diff(centers)<0.))
        events=[e['stage'] for e in p.events]
        self.assertNotIn('HEIGHT_ADJUST',events)
        self.assertEqual(events.count('PAINT'),6)
        self.assertEqual(events.count('STAND'),5)
        rows=np.asarray(p.rows);stages=np.asarray(p.stage_trace);indices=np.asarray(p.station_trace)
        heights=np.asarray(p.height_trace);trace=np.asarray(p.tracking_trace)
        paint=stages=='PAINT'
        for index in range(6):
            selected=paint & (indices==index)
            self.assertGreater(rows[selected,3].max()-rows[selected,3].min(),.24)
            self.assertGreater(np.ptp(heights[selected]),.26)
            self.assertTrue(np.all(np.diff(trace[selected,2])<=1e-10))
            self.assertGreater(trace[selected,2][0]-trace[selected,2][-1],.47)
            self.assertGreater(np.mean(rows[selected,6]>.5),.98)
        self.assertLess(trace[paint,4].max(),.02)
        self.assertLess(p.max_force,10.)
        self.assertAlmostEqual(rows[paint,6].mean(),3.,delta=.4)
        np.testing.assert_equal(rows[paint,12:15],0.)
        transfer=np.isin(stages,['STAND','TRANSFER'])
        self.assertLess(rows[transfer,6].max(),.15)
        self.assertLess(np.abs(np.diff(rows[:,3])).max(),.02)
        self.assertTrue(np.all(np.diff(rows[:,8])>=0.))
        self.assertLess(np.rad2deg(rows[:,5].max()),30.)
        self.assertGreater(rows[:,3].min(),.45)
        self.assertTrue(np.all(p.data.xfrc_applied==0.))
        arm=np.asarray(p.qpos_trace)[:,p.qadr[18:]]
        self.assertGreater(np.minimum(arm-p.contract.lower[18:],p.contract.upper[18:]-arm).min(),.35)
        np.testing.assert_allclose(np.asarray(p.observation_trace)[:,-1],heights,atol=3e-8)
        for i in np.flatnonzero(paint)[::100]:
            np.testing.assert_allclose(p.action_trace[i],p.policy(p.observation_trace[i]),atol=1e-7)


if __name__=='__main__':
    unittest.main()
