"""Secondary adjudication for persistent solver bias after normal 5 s settling fails."""
from math import hypot
from .measure import ObservedWorld
from .rules import valid_ids, STEP
from .scenarios import board
from .world import DT

NOT_SETTLED='停表后棋子仍未静止，未裁定成绩'


def verify_quiet(samples):
    """Reject any motion near a scoring boundary. Never adjust coordinates."""
    if len(samples) != 1000//STEP + 1:
        raise ValueError('复核时长不足')
    reference=valid_ids(samples[0])
    if any(valid_ids(frame)!=reference for frame in samples):
        raise RuntimeError('停表复核期间进门状态发生变化')
    worst=0.
    for xy in zip(*samples, strict=True):
        x,y=zip(*xy)
        extent=hypot(max(x)-min(x),max(y)-min(y))
        worst=max(worst,extent)
        # Protect all four goal lines for both colours, even for wrong-goal pieces.
        if extent>.25 or (extent>.001 and min(
            min(abs(abs(a)-1133.5),abs(abs(a)-1466.5),abs(abs(b)-266.5))
            for a,b in xy)<=1.):
            raise RuntimeError('停表振幅过大或在门线附近，需人工复查')
    return round(worst,6)


class CheckedWorld(ObservedWorld):
    def settle(self):
        try:
            return super().settle()
        except RuntimeError as e:
            if str(e)!=NOT_SETTLED:
                raise
        samples=[self.xy()]
        for _ in range(1000//STEP):
            self.space.step(DT)
            if not all(b.velocity.length<.1 and abs(b.angular_velocity)<.01 for b in self.pucks):
                raise RuntimeError('停表复核期间仍有机械运动')
            samples.append(self.xy())
        self.review_mm=verify_quiet(samples)
        return 6000


class CheckedStop:
    """Use only on exact replay of a game that did not pass the normal stop test."""
    def world_factory(self,cfg,rnd):
        if rnd:
            return super().world_factory(cfg,rnd)
        self.checked=CheckedWorld(cfg,rnd,board(cfg.seed,self.width),self.tick)
        return self.checked

    def summary(self,data):
        result=super().summary(data)
        result['settle_review_mm']=self.checked.review_mm
        return result
