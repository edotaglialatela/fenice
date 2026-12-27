---
title: Fenice
nav: Overview
section: Start here
order: 0
layout: home
tagline: A finite-volume solver for compressible flow. Euler and Navier-Stokes in 2-D and 3-D on Cartesian grids, with adaptive refinement and bodies immersed in the mesh.
---

<div class="claims">
<p><strong>2-D and 3-D</strong>Euler and Navier-Stokes, one solver</p>
<p><strong>The same bits</strong>on any number of threads and MPI ranks</p>
<p><strong>Verified</strong>against exact solutions and reference data</p>
<p><strong>Open source</strong>C++17, MIT licence; Windows, Linux and macOS</p>
</div>

<div class="start">
<div>
<h2 id="try-it-in-three-commands">Try it in three commands</h2>
<p><strong>Fenice</strong> (Italian for <em>phoenix</em>) simulates compressible gas flow. You describe a problem in a small text file, run one command, and open the result in ParaView.</p>
<p>Results go to <code>results/&lt;case&gt;/</code>: open the <code>&lt;case&gt;.pvd</code> file. <a href="{{root}}guide/getting-started.html">Getting started</a> walks through the first run step by step.</p>
</div>
<pre class="codehilite"><code><span class="c1"># build the solver and run its unit tests</span>
.\cpp\build.ps1 -Test
<span class="c1"># run a benchmark</span>
build\release\fenice.exe --case <span class="s2">"Sod Shock Tube"</span>
<span class="c1"># or set up and start a run in a window</span>
python gui\run.py</code></pre>
</div>

## What it can do

<div class="features">
<div class="feature wide"><img src="{{root}}img/covers/riemann-2d.webp" alt="Density of a two-dimensional Riemann problem: four shocks meet and roll up a jet">
<div><h3>Shocks and smooth flow</h3>
<p>HLLC and low-Mach HLLC Riemann solvers; first order, MUSCL with five limiters or WENO5-Z reconstruction; explicit Euler, SSP-RK2 and SSP-RK3 in time. See <a href="{{root}}modules/Schemes.html">spatial schemes</a> and <a href="{{root}}modules/TimeScheme.html">time integration</a>.</p></div></div>
<div class="feature wide"><img src="{{root}}img/covers/airfoil.webp" alt="Adaptive mesh round an airfoil, fine at the body and in the wake, over the vorticity">
<div><h3>Adaptive meshes</h3>
<p>Cell-based refinement, a quadtree in 2-D and an octree in 3-D, with subcycling in time, also on many MPI ranks. See <a href="{{root}}modules/AMR.html">adaptive refinement</a>.</p></div></div>
<div class="feature"><img src="{{root}}img/covers/cylinder-supersonic.webp" alt="Numerical schlieren of the bow shock of a cylinder at Mach 2">
<div><h3>Bodies in the flow</h3>
<p>A cylinder, a sphere or any closed polygon on the Cartesian grid, with a conservative cut-cell wall; lift, drag and moment are monitored. See <a href="{{root}}ibm/wall.html">the wall</a>.</p></div></div>
<div class="feature"><img src="{{root}}img/covers/compressible-hit.webp" alt="Vorticity in a slice of compressible turbulence">
<div><h3>Physics</h3>
<p>Ideal and stiffened gas, viscosity, body forces and your own <code>[source]</code> expressions; <a href="{{root}}turbulence/les.html">LES with the Smagorinsky and WALE models</a> on 3-D meshes, the <a href="{{root}}turbulence/sst.html">k-omega SST model</a> for the mean flow. See the <a href="{{root}}cases/compressible-hit.html">turbulence comparison</a>.</p></div></div>
<div class="feature"><img src="{{root}}img/gui_workbench.png" alt="The Fenice workbench">
<div><h3>Tools</h3>
<p>A desktop <a href="{{root}}guide/gui.html">workbench</a> with a viewer and analysis tools (spectra, modal decomposition, sensitivity), and a library of <a href="{{root}}guide/validation.html">validation studies</a>.</p></div></div>
<div class="feature wide"><div><h3>Parallel and reproducible</h3>
<p>OpenMP threads and MPI ranks give the same bits as a serial run; the regression suite checks it. See <a href="{{root}}guide/testing.html">testing</a>.</p></div></div>
<div class="feature wide"><div><h3>Output and restart</h3>
<p>VTK snapshots for ParaView, force and norm monitors, checkpoints that resume a run bit for bit, and hot start from a run on another mesh. See <a href="{{root}}modules/IO.html">output</a>.</p></div></div>
</div>

## Results

Every picture is a computed flow. Each benchmark, with the command that reproduces it, is in the [gallery]({{root}}cases/index.html).

{{showcase}}

## I want to...

<div class="paths">
<a href="{{root}}guide/getting-started.html"><strong>Run a first case</strong><span>Install Fenice, run a benchmark, open the result</span></a>
<a href="{{root}}guide/examples.html"><strong>Start from an example</strong><span>Seven cases to run and copy: moving bodies, STL files, SI units, turbulence</span></a>
<a href="{{root}}guide/parameters.html"><strong>Change a setting</strong><span>Mesh, scheme, boundaries, time: every parameter</span></a>
<a href="{{root}}guide/writing-cases.html"><strong>Set up my own problem</strong><span>Write a test case in a text file</span></a>
<a href="{{root}}guide/gui.html"><strong>Use the graphical front end</strong><span>The workbench and the setup window</span></a>
<a href="{{root}}guide/performance.html"><strong>Make a run faster</strong><span>Threads, ranks and what a run costs</span></a>
<a href="{{root}}modules/overview.html"><strong>Understand the methods</strong><span>How Fenice works, and which scheme to choose</span></a>
<a href="{{root}}cases/index.html"><strong>See the results</strong><span>The gallery of test cases</span></a>
<a href="{{root}}guide/validation.html"><strong>Judge the results</strong><span>Validation studies and what they establish</span></a>
<a href="{{root}}api/index.html"><strong>Read or extend the code</strong><span>The C++ API reference</span></a>
</div>
