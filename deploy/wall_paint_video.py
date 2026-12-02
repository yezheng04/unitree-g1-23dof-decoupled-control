"""Render the painting simulation and its measured telemetry (optional Pillow/imageio)."""
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


TEAL = (23, 190, 155)
WHITE = (231, 238, 240)
MUTED = (153, 173, 184)
GOLD = (194, 158, 67)
STAGES = dict(SCAN='观察墙面', APPROACH='靠近墙面', SETTLE='站稳', REACH='抬臂',
              CONTACT='建立接触', PAINT='覆盖涂刷', DONE='涂刷完成',
              RETRACT='脱离墙面', STOW='收回右臂', TRANSFER='调整站位', TRANSFER_SETTLE='换位停稳',
              HEIGHT_ADJUST='下蹲调整高度', STAND='站起准备移动')


def paint_geoms(scene, coverage, active_patch=None):
    """Merge identical raster rows to render the measured footprint with few boxes."""
    mask = coverage.mask
    nz, nx = mask.shape
    row = 0
    while row < nz:
        end = row+1
        while end < nz and np.array_equal(mask[row], mask[end]):
            end += 1
        edges = np.diff(np.r_[False, mask[row], False].astype(int))
        for left, right in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if scene.ngeom >= scene.maxgeom:
                raise RuntimeError('Paint visualization exceeded scene geometry capacity')
            geom = scene.geoms[scene.ngeom]
            s = coverage.scene
            pos = np.array([s.wall_x-.0015, s.patch_y-s.patch_width/2+(left+right)/2*s.patch_width/nx,
                            s.patch_z-s.patch_height/2+(row+end)/2*s.patch_height/nz])
            size = np.array([.0005, (right-left)*s.patch_width/2/nx, (end-row)*s.patch_height/2/nz])
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, size, pos,
                               np.eye(3).ravel(), np.array([.02, .72, .54, 1.]))
            geom.emission = .25
            scene.ngeom += 1
        row = end

    if active_patch is not None:
        p = active_patch
        for sign in (-1, 1):
            for size, pos in [([.001, .0015, p.patch_height/2+.0015],
                               [p.wall_x-.003, p.patch_y+sign*p.patch_width/2, p.patch_z]),
                              ([.001, p.patch_width/2+.0015, .0015],
                               [p.wall_x-.003, p.patch_y, p.patch_z+sign*p.patch_height/2])]:
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                                   np.array(size), np.array(pos), np.eye(3).ravel(), np.array([1., .7, .15, 1.]))
                scene.ngeom += 1


class VideoRecorder:
    def __init__(self, demo, output, *, fps=25, speed=2.):
        self.demo, self.output, self.fps, self.speed = demo, output, fps, speed
        self.frame_count = 0
        output.mkdir(parents=True, exist_ok=True)
        self.renderer = mujoco.Renderer(demo.model, height=672, width=960)
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 35., -13., 2.55
        self.option = mujoco.MjvOption()
        self.option.sitegroup[:] = 0
        self.option.geomgroup[0] = 0
        candidates = [Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'),
                      Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
        font = next((p for p in candidates if p.is_file()), None)
        self.chinese = font is not None
        self.fonts = {size: ImageFont.truetype(str(font), size) if font else ImageFont.truetype('DejaVuSans.ttf', size)
                      for size in (14, 16, 18, 22)}
        self.latin_fonts = {size: ImageFont.truetype('DejaVuSans.ttf', size) for size in self.fonts}
        options = dict(fps=fps, codec='libx264', quality=8, macro_block_size=1,
                       ffmpeg_params=['-movflags', '+faststart'])
        self.writers = [imageio.get_writer(str(output/f'wall_paint_{i}.mp4'), **options) for i in (1, 2)]
        self.saved_stages = set()

    def text(self, draw, pos, zh, en, size=16, fill=WHITE):
        x, y = pos
        for char in (zh if self.chinese else en):
            font = self.latin_fonts[size] if ord(char) < 256 else self.fonts[size]
            draw.text((x, y), char, font=font, fill=fill)
            x += draw.textlength(char, font=font)

    def render(self):
        p = self.demo
        self.camera.lookat[:] = [.5*p.data.qpos[0]+.5*p.scene.wall_x, .5*p.data.qpos[1]+.5*p.scene.patch_y, .86]
        self.camera.distance = max(2.55, 2.4+p.scene.patch_width*.5)
        self.renderer.update_scene(p.data, camera=self.camera, scene_option=self.option)
        paint_geoms(self.renderer.scene, p.coverage, p.active_patch if len(p.stations)>1 else None)
        canvas = Image.new('RGB', (1280, 720), (13, 22, 32))
        canvas.paste(Image.fromarray(self.renderer.render()), (0, 48))
        draw = ImageDraw.Draw(canvas)
        self.text(draw, (20, 6), 'G1 · 墙面涂刷 / MuJoCo', 'G1 / WALL PAINTING / MuJoCo', 22)
        self.text(draw, (20, 31), f'IsaacLab 22000 | 23 自由度 | 物理闭环 | {self.speed:g} 倍速',
                  f'Isaac Lab 22000 | 23 DoF | Physics simulation | {self.speed:g}x', 14, MUTED)
        continuous = hasattr(p, 'stroke_speed')
        title = f"{'刷列' if continuous else '工作区'} {p.station_index+1} / {len(p.stations)}" if p.stations else '规划涂刷路径'
        self.text(draw, (982, 14), title, f'STATION {p.station_index+1}/{len(p.stations)}', 22)
        draw.rounded_rectangle((978, 56, 1262, 92), radius=4, fill=(25, 80, 77))
        label = '边下蹲边向下刷' if continuous and p.stage == 'PAINT' else ('边缘补刷' if p.stage == 'PAINT' and p.touchup is not None else STAGES[p.stage])
        self.text(draw, (990, 63), label, p.stage, 18)
        planned_gap = f"{p.standoff_plan['distance_m']:.3f} m" if p.standoff_plan else '--'
        fields = [('仿真时间', 'Simulation time', f'{p.data.time:5.1f} s'),
                  ('规划站距', 'Planned gap', planned_gap),
                  ('骨盆目标/实际', 'Pelvis cmd/actual', f'{p.height_command:.2f}/{p.data.qpos[2]:.2f} m'),
                  ('法向接触力', 'Contact force', f'{p.force:.2f} N'),
                  ('滚筒宽 / 直径', 'Roller width/diameter', f'{2*(p.scene.brush_halfwidth+p.scene.brush_radius)*100:g}/{p.scene.brush_radius*200:g} cm'),
                  ('目标区域', 'Target patch', f'{p.scene.patch_width*100:g} x {p.scene.patch_height*100:g} cm'),
                  ('实际覆盖率', 'Measured coverage', f'{p.coverage.fraction*100:.1f}%')]
        for i, (zh, en, value) in enumerate(fields):
            y = 107+26*i
            self.text(draw, (985, y), zh, en)
            self.text(draw, (1150, y), value, value)
        self.text(draw, (985, 294), '实际接触覆盖 / 2 mm 网格', 'Contact coverage / 2 mm cells', 14, MUTED)
        mask = np.where(p.coverage.mask[::-1, :, None], np.array(TEAL), np.array((32, 49, 61))).astype(np.uint8)
        if continuous:
            mask = mask[:, ::-1]  # Facing +X: +Y is the left side of the wall.
        scale = 240/max(p.scene.patch_width, p.scene.patch_height)
        map_w, map_h = round(p.scene.patch_width*scale), round(p.scene.patch_height*scale)
        map_x, map_y = 998+(240-map_w)//2, 323+(240-map_h)//2
        canvas.paste(Image.fromarray(mask).resize((map_w, map_h), Image.Resampling.NEAREST), (map_x, map_y))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((map_x-1, map_y-1, map_x+map_w, map_y+map_h), outline=GOLD, width=2)
        if p.stations:
            start = (p.active_patch.patch_y-p.active_patch.patch_width/2-(p.scene.patch_y-p.scene.patch_width/2))/p.scene.patch_width
            end = start+p.active_patch.patch_width/p.scene.patch_width
            if continuous:
                start,end = 1-end,1-start
            top = (p.scene.patch_z+p.scene.patch_height/2-p.active_patch.patch_z-p.active_patch.patch_height/2)/p.scene.patch_height
            bottom = top+p.active_patch.patch_height/p.scene.patch_height
            draw.rectangle((map_x+start*map_w, map_y+top*map_h, map_x+end*map_w, map_y+bottom*map_h), outline=(255,205,95), width=2)
            self.text(draw, (985, 548), f"{'本列' if continuous else '本站'}覆盖 {p.strip_coverage()*100:.1f}%", f'Station coverage: {p.strip_coverage()*100:.1f}%', 14, MUTED)
        self.text(draw, (985, 580), '接触力 / 最近 10 秒', 'Contact force / last 10 s', 14, MUTED)
        x0, y0, w, h = 984, 606, 272, 78
        draw.rectangle((x0, y0, x0+w, y0+h), fill=(22, 37, 48))
        for level in (0, 3, 10):
            y = y0+h-level/10*h
            draw.line((x0, y, x0+w, y), fill=(48, 82, 86) if level == 3 else (39, 55, 66))
        rows = np.asarray(p.rows[-500:])
        if len(rows) > 1:
            pts = [(x0+(r[0]-p.data.time+10)/10*w, y0+h-np.clip(r[6], 0, 10)/10*h) for r in rows]
            draw.line(pts, fill=TEAL, width=2)
        arm_q = p.data.qpos[p.qadr[18:]]
        margin = np.rad2deg(np.minimum(arm_q-p.contract.lower[18:], p.contract.upper[18:]-arm_q).min())
        self.text(draw, (985, 695), f'右臂最小限位余量 {margin:.1f}°', f'Min arm joint margin: {margin:.1f} deg', 14, MUTED)
        self.writers[0].append_data(np.asarray(canvas))
        # Same physics, a second presentation matching the reference's map inset.
        with_map = canvas.copy()
        self.minimap(with_map)
        self.writers[1].append_data(np.asarray(with_map))
        stage_key = f'{p.station_index+1}_{p.stage.lower()}'
        if stage_key not in self.saved_stages:
            with_map.save(self.output/f'{stage_key}.png')
            self.saved_stages.add(stage_key)
        if p.stage == 'DONE':
            with_map.save(self.output/'preview.png')
        self.frame_count += 1

    def minimap(self, image):
        p = self.demo
        d = ImageDraw.Draw(image)
        d.rectangle((20, 504, 242, 700), fill=(12, 24, 35), outline=(57, 78, 88))
        self.text(d, (30, 512), '俯视地图 · 仿真位置', 'TOP VIEW / SIM STATE', 14, GOLD)
        # World x points up; world y points left. Robot and wall use current poses.
        def point(x, y):
            return (131-y*70, 676-x*100)
        d.line([point(p.scene.wall_x, -1.2), point(p.scene.wall_x, 1.2)], fill=GOLD, width=3)
        for i, station in enumerate(p.stations):
            sx, sy = point(p.scene.wall_x-station['plan']['distance_m'], station['base_y'])
            d.ellipse((sx-3,sy-3,sx+3,sy+3), outline=GOLD if i==p.station_index else MUTED)
        path = [point(r[1],r[2]) for r in p.rows[::10]]
        if len(path)>1:
            d.line(path,fill=(55,100,110),width=1)
        self.text(d, (106, 538), '墙面', 'WALL', 14, MUTED)
        x, y = point(*p.data.qpos[:2])
        d.ellipse((x-4, y-4, x+4, y+4), fill=TEAL)
        rotation = p.data.xmat[p.model.body('pelvis').id].reshape(3, 3)
        q = point(*(p.data.qpos[:2]+.12*rotation[:2, 0]))
        d.line((x, y, *q), fill=WHITE, width=2)
        d.rectangle((24, 550, 238, 690), outline=(38, 59, 71))

    def close(self):
        for writer in self.writers:
            writer.close()
        self.renderer.close()
