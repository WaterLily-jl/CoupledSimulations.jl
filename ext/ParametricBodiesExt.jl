module ParametricBodiesExt

using CoupledSimulations
import CoupledSimulations: body_pnts, store_body, revert_body
import ParametricBodies
import ParametricBodies: NurbsCurve, ParametricBody

body_pnts(body::ParametricBody) = body.curve.pnts
store_body(body::ParametricBody) = (copy(body.curve.pnts),copy(body.dotS.pnts))
function revert_body(body::ParametricBody, stored)
    pts,dpts = stored
    curve = NurbsCurve(pts,body.curve.knots,body.curve.wgts)
    dotS = NurbsCurve(dpts,body.curve.knots,body.curve.wgts)
    # rebuild the locator through ParametricBodies' own API rather than constructing one here:
    # a bare `NurbsLocator(curve)` drops whatever the locator had cached about the body (the
    # far-field thickness bound, on versions that carry one), which silently disables its
    # cheap rejection from the first reverted sub-iteration onwards
    locate = ParametricBodies.update!(body.locate,curve,zero(eltype(pts)))
    ParametricBody(curve,dotS,locate,body.map,body.scale,body.half_thk,body.boundary)
end

end
