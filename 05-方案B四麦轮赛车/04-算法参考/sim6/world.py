"""Rigid bodies in the field plane. Only Chipmunk contacts move a piece."""
from math import cos, sin
from pathlib import Path
import sys

try:
    import pymunk as pm
except ModuleNotFoundError:
    # The local project was set up with an isolated --target install.
    private = Path(__file__).resolve().parents[1] / '.v6pkgs'
    if (sys.platform=='win32' and sys.version_info[:2]==(3,13)
            and sys.maxsize>2**32 and private.is_dir()):
        sys.path.insert(0, str(private))
    try:
        import pymunk as pm
    except ImportError as err:
        raise ImportError('请先在 04-算法参考 执行 python -m pip install -r sim6/requirements.txt') from err

from .rules import STARTS, STEP, R, layout, drill

CAR, PUCK, WALL = 1, 2, 3
DT = STEP / 1000


def shape_props(s, kind, friction):
    s.collision_type = kind
    s.friction = friction
    s.elasticity = .16
    return s


def make_car(space, origin, mass):
    """B01 wheel and deck projections plus a rectangular approximation of B03."""
    b = pm.Body(mass, pm.moment_for_box(mass, (240, 224)))
    b.position = origin[:2]
    b.angle = origin[2]
    space.add(b)
    def rect(x0, x1, y0, y1):
        points = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        space.add(shape_props(pm.Poly(b, points), CAR, .56))
    rect(-110, 110, -84, 84)
    for x in (-80, 80):
        for y in (-105, 105):
            rect(x-32.5, x+32.5, y-16, y+16)
    rect(131, 135, -86, 86)
    for side in (-1, 1):
        rect(131, 157, side*88-2, side*88+2)
        rect(110, 131, side*60-9, side*60+9)
    return b


def make_puck(space, xy, cfg):
    m = cfg.piece_g/1000
    b = pm.Body(m, pm.moment_for_circle(m, 0, R))
    b.position = xy
    s = shape_props(pm.Circle(b, R), PUCK, .47)
    # A zero-bias joint is a bounded velocity constraint, not a position spring.
    slide = pm.PivotJoint(space.static_body, b, (0, 0), (0, 0))
    slide.max_bias = 0
    slide.max_force = cfg.friction * m * 9810
    spin = pm.GearJoint(space.static_body, b, 0., 1.)
    spin.max_bias = 0
    spin.max_force = slide.max_force * R * 2/3
    space.add(b, s, slide, spin)
    return b


class World:
    def __init__(self, cfg, rnd=0, *, positions=None):
        self.cfg = cfg
        self.space = sp = pm.Space()
        sp.iterations = 24
        sp.collision_slop = .04
        sp.collision_bias = .75**100
        for x in (-1500, 1500):
            wall = pm.Segment(sp.static_body, (x, -1000), (x, 1000), 0)
            sp.add(shape_props(wall, WALL, .6))
        for y in (-1000, 1000):
            wall = pm.Segment(sp.static_body, (-1500, y), (1500, y), 0)
            sp.add(shape_props(wall, WALL, .6))
        self.cars = [make_car(sp, a, m/1000) for a, m in zip(STARTS, cfg.masses)]
        points = positions if positions is not None else (
            drill() if cfg.scene=='drill' and not rnd else layout(cfg.seed,rnd))
        self.pucks = [make_puck(sp, p, cfg) for p in points]
        self.by_body = {b:i for i, b in enumerate(self.pucks)}
        self.contacts = [set(), set()]
        self.hit = False
        self.jam_ms = 0
        self.walls = set()
        sp.on_collision(CAR, PUCK, post_solve=self._touch)
        sp.on_collision(CAR, CAR, post_solve=self._bump)
        sp.on_collision(CAR, WALL, post_solve=self._wall)

    def _touch(self, arb, space, data):
        car, disk = arb.shapes
        self.contacts[self.cars.index(car.body)].add(self.by_body[disk.body])

    def _bump(self, arb, space, data):
        self.hit = True

    def _wall(self, arb, space, data):
        self.walls.add(self.cars.index(arb.shapes[0].body))

    def xy(self):
        return [tuple(b.position) for b in self.pucks]

    def step(self, twists):
        self.contacts = [set(), set()]
        self.hit = False
        self.walls.clear()
        for b, (u, v, w) in zip(self.cars, twists, strict=True):
            # Traction follows the virtual wheel plant with finite force/torque.
            # Do not prescribe displacement or overwrite collision velocities.
            c, s = cos(b.angle), sin(b.angle)
            u, v = u*self.cfg.forward, v*self.cfg.lateral
            target = pm.Vec2d(c*u-s*v, s*u+c*v)
            dv = target - b.velocity
            b.force = dv * (b.mass * min(32., 2500/max(.01, dv.length)))
            b.torque = b.moment * max(-22., min(22., (w-b.angular_velocity)*38.))
        self.space.step(DT)
        stuck = self.hit and all(b.velocity.length < 14 and abs(b.angular_velocity) < .12
                                 for b in self.cars)
        self.jam_ms = self.jam_ms+STEP if stuck else 0

    def reset_cars(self):
        # Never place cars on top of pucks or silently delete an obstruction.
        for x, y, a in STARTS:
            for b in self.pucks:
                d = (b.position.x-x)*cos(a)
                if -120-R <= d <= 157+R and abs(b.position.y-y) <= 125+R:
                    return False
        for b in self.cars:
            self.space.remove(*b.shapes, b)
        self.cars = [make_car(self.space, a, m/1000) for a, m in zip(STARTS, self.cfg.masses)]
        self.jam_ms = 0
        self.hit = False
        self.contacts = [set(), set()]
        self.walls.clear()
        return True

    def freeze(self):
        for b in self.cars:
            b.body_type = pm.Body.KINEMATIC
            b.velocity = (0, 0)
            b.angular_velocity = 0.

    def settle(self):
        # Chipmunk resolves overlap with a bias velocity separate from the
        # measured body velocity. A stopped puck can still be moving off a wall.
        stable = 0
        for i in range(500):
            before = [b.position for b in self.pucks]
            self.space.step(DT)
            quiet = all(b.velocity.length < .1 and abs(b.angular_velocity) < .01 and
                        b.position.get_distance(p)<.0005 for b,p in zip(self.pucks,before))
            stable = stable+1 if quiet else 0
            if stable >= 3:
                return (i+1)*STEP
        raise RuntimeError('停表后棋子仍未静止，未裁定成绩')
