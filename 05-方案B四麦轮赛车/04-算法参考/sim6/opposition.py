"""Opponent-mobility control. Keep the tested car on the unmodified auto policy."""
from dataclasses import replace

from .ablation import NAMES as PREVIOUS
from .measure import MeasuredMatch

NAMES = {**PREVIOUS,'solo':'对手静止'}


class StationaryMatch(MeasuredMatch):
    def __init__(self,base,dll,width,variant,side):
        if variant!='solo':
            raise ValueError('solo only')
        super().__init__(base,dll,width,'auto',side)
        self.cfg=replace(self.cfg,**{('red','white')[1-side]:'idle'})

    def summary(self,data):
        return dict(super().summary(data),variant='solo')

    def run(self):
        data=super().run()
        data['case'].update(variant='solo',description=NAMES['solo'])
        return data
