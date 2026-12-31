from woodtorch.render.notes.arrow import Arrow
from woodtorch.render.notes.mark import Mark
from woodtorch.render.notes.measure import Measure
from woodtorch.render.notes.turn import Turn

Note = Measure | Arrow | Turn | Mark
