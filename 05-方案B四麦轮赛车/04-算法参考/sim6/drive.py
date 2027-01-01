"""In-process desktop bridge. One isolated temporary library per match."""
import ctypes as ct
import os
from contextlib import contextmanager
from math import cos, sin, remainder, tau
from pathlib import Path
from shutil import which
import subprocess
import tempfile

from protocol import command, POSE_GAIN
from .rules import STARTS, STEP


@contextmanager
def controller(request='auto'):
    if request not in ('auto', 'python', 'c'):
        raise ValueError('controller')
    if request == 'python' or (request == 'auto' and not which('gcc')):
        yield None
        return
    if not which('gcc'):
        raise RuntimeError('未找到 GCC，可用 --drive python 运行简化底盘')
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='arena6-') as tmp:
        lib = Path(tmp) / ('drive.dll' if os.name == 'nt' else 'drive.so')
        subprocess.run(['gcc', '-std=c99', '-O2', '-Wall', '-Wextra', '-Werror',
                        '-DSIMULATOR_ONLY', '-shared', '-fPIC', str(here/'sim_drive.c'),
                        str(here.parent/'motion.c'), '-o', str(lib), '-lm'],
                       check=True, timeout=45, cwd=tmp,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        dll = ct.CDLL(str(lib))
        dll.sim_init.argtypes = [ct.c_int, ct.c_float, ct.c_float, ct.c_float]
        dll.sim_rx.argtypes = [ct.c_int, ct.c_char_p]
        dll.sim_step.argtypes = [ct.c_int, ct.c_float, ct.POINTER(ct.c_float)]
        try:
            yield dll
        finally:
            # No function or plant instance is used after leaving this context.
            import _ctypes
            (_ctypes.FreeLibrary if os.name == 'nt' else _ctypes.dlclose)(dll._handle)


class Drive:
    def __init__(self, dll, team):
        self.dll, self.team = dll, team
        self.pose = STARTS[team]
        self.speed = (0., 0., 0.)
        self.wheels = (0.,)*4
        self.ref = (0., 0., 0.)
        self.armed = True
        self.ms = self.last_rx = self.age = self.seq = 0
        self.buf = (ct.c_float*10)()
        if dll and not dll.sim_init(team, *self.pose):
            raise RuntimeError('模拟控制器初始化失败')

    def send(self, cmd, age, delta=None, lost=False):
        self.seq += 1
        if lost or not self.armed or age > 130:
            return False
        packet = command(self.seq, 1, cmd, age_ms=age, correction=delta)
        if self.dll and not self.dll.sim_rx(self.team, packet):
            self.armed = False
            return False
        self.last_rx, self.age = self.ms, age
        self.ref = tuple(map(round, cmd))
        if delta and not self.dll:
            x,y,a = self.pose
            u,v,w = (round(d)*POSE_GAIN for d in delta)
            self.pose = x+u, y+v, remainder(a+w/1000, tau)
        return True

    def step(self, gyro):
        self.ms += STEP
        if self.dll:
            self.armed = bool(self.dll.sim_step(self.team, gyro, self.buf))
            self.speed = tuple(self.buf[:3])
            self.pose = tuple(self.buf[3:6])
            self.wheels = tuple(self.buf[6:])
        else:
            # Portable kinematic comparison only. No PI, PWM or encoder quantisation.
            if self.ms-self.last_rx >= 120 or self.ms-self.last_rx+self.age > 150:
                self.armed = False
            if not self.armed:
                self.speed = (0., 0., 0.)
            elif self.ms % 20 == STEP:
                u,v,w = (a+max(-d,min(d,b-a)) for a,b,d in
                         zip(self.speed, (self.ref[0],self.ref[1],self.ref[2]/1000),
                             (16.,16.,.08)))
                scale = max(1., (abs(u)+abs(v)/.94+185*abs(w))/520)
                self.speed = u/scale,v/scale,w/scale
            u,v,w = self.speed
            l,k = v/.94,w*185
            self.wheels = tuple(q/32.5 for q in (u-l-k,u+l+k,u+l-k,u-l+k))
            x,y,a = self.pose
            dt = STEP/1000
            self.pose = (x+(u*cos(a)-v*sin(a))*dt, y+(u*sin(a)+v*cos(a))*dt,
                         remainder(a+gyro*dt, tau))
        return self.speed
