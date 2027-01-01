"""Experimental arm, used only by explicit V6.1 Monte Carlo jobs."""
from .measure import MeasuredMatch
from .scenarios import NAMES as ORIGINAL

NAMES = {**ORIGINAL,'staged':'仅首推偏侧'}


class FirstLaneMatch(MeasuredMatch):
    """Use the original ranking through first push onset, then drop its lane prior.

    The selected trajectory is already fixed when the push event is emitted.
    A failed approach or replan before that event is not a first push.
    """
    def __init__(self,base,dll,width,variant,side):
        if variant!='staged':
            raise ValueError('staged only')
        self.started_round=None
        super().__init__(base,dll,width,'auto',side)

    def controllers(self):
        super().controllers()
        self.pilots[self.side].lane_prior = self.started_round!=self.rnd

    def emit(self,kind,team,note,ids=None):
        super().emit(kind,team,note,ids)
        if team==self.side and kind=='push':
            self.started_round=self.rnd
            self.pilots[team].lane_prior=False

    def summary(self,data):
        return dict(super().summary(data),variant='staged')

    def run(self):
        data=super().run()
        data['case'].update(variant='staged',description=NAMES['staged'])
        return data
