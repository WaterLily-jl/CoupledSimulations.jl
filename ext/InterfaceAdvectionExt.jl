module InterfaceAdvectionExt

using CoupledSimulations
import CoupledSimulations: store_flow, store_flow!, revert_flow!
import InterfaceAdvection: TwoPhaseSimulation

# the volume fraction is the only two-phase state carried from one step to the next: the
# interface reconstruction and the momentum are rebuilt from it and `flow.u` each step, and
# the body moments (`intf.β₀`) are remeasured by `sim_step!(sim;remeasure=true)`
store_flow(sim::TwoPhaseSimulation) = copy(sim.intf.f)
store_flow!(f, sim::TwoPhaseSimulation) = copyto!(f, sim.intf.f)
revert_flow!(sim::TwoPhaseSimulation, f) = copyto!(sim.intf.f, f)

end
