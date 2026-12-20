SetFactory("Built-in");
L_in = 2.0;
L_out = 4.0;
r_t = 0.5;
r_in = 1.2;
r_out = 1.1;
N_conv = 25;
N_div = 40;
lc_throat = 0.04;
lc_ends = 0.12;

p_in_axis = newp; Point(p_in_axis) = {-L_in, 0, 0, lc_ends};
p_out_axis = newp; Point(p_out_axis) = {L_out, 0, 0, lc_ends};
wall_pts[] = {};
For i In {0:N_conv}
  t = i / N_conv;
  x = -L_in * (1.0 - t);
  r = r_t + 0.5 * (r_in - r_t) * (1.0 + Cos(Pi * t));
  lc = lc_ends + (lc_throat - lc_ends) * t;
  p = newp; Point(p) = {x, r, 0, lc};
  wall_pts[] += {p};
EndFor
For i In {1:N_div}
  t = i / N_div;
  x = L_out * t;
  r = r_t + 0.5 * (r_out - r_t) * (1.0 - Cos(Pi * t));
  lc = lc_throat + (lc_ends - lc_throat) * t;
  p = newp; Point(p) = {x, r, 0, lc};
  wall_pts[] += {p};
EndFor

l_inlet = newl; Line(l_inlet) = {p_in_axis, wall_pts[0]};
l_wall = newl; Spline(l_wall) = {wall_pts[]};
l_outlet = newl; Line(l_outlet) = {wall_pts[#wall_pts[] - 1], p_out_axis};
l_axis = newl; Line(l_axis) = {p_out_axis, p_in_axis};
cl_fluid = newcl; Curve Loop(cl_fluid) = {-l_axis, -l_outlet, -l_wall, -l_inlet};
s_fluid = news; Plane Surface(s_fluid) = {cl_fluid};

Physical Curve("INLET") = {l_inlet};
Physical Curve("WALL") = {l_wall};
Physical Curve("OUTLET") = {l_outlet};
Physical Curve("AXIS") = {l_axis};
Physical Surface("FLUID") = {s_fluid};
Mesh.MshFileVersion = 4.1;

// Apply the wall spacing through the channel, including the spline interior.
Field[1] = MathEval;
Field[1].F = Sprintf("%g + %g * (Abs(x) * %g + x * (%g))", lc_throat, lc_ends-lc_throat, 0.5/L_in+0.5/L_out, 0.5/L_out-0.5/L_in);
Background Field = 1;
