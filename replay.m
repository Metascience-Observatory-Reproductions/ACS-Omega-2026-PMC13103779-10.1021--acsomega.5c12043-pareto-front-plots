% Regenerate the plotted dots of Figures 6 and 7 of Meng, Piao & Liu, "Collaborative Operation
% Optimization of a Hybrid Electrolyzer Fleet for an Integrated Wind-Solar-to-Ammonia System",
% ACS Omega 11(15), 2026, https://doi.org/10.1021/acsomega.5c12043, from MATLAB's randn after rng(123).
% Runs in MATLAB and in GNU Octave.
%
% The published values are the dot positions read from the PDF by extract_figure_points.py (the
% CSV next to this file, axes.csv for the axis calibration). The recipe is the same as in replay.py:
%   Figure 7: 150 points 2.5 + 0.4 z, 75 + 2 z (draws 1-300), then 50 points 2.5 + 1.8 z, 75 + 7 z (301-400)
%   Figure 6: 200 points 2.5 + 0.8 z, 75 + 3 z (draws 401-800)
% a point gets a dot only when its x lies in [0.5, 4.5]. A dot position in a PDF has no printed
% digits, so each coordinate is compared within 0.005 pt (converted to axis units).
%
% MATLAB: rng(123); randn is MATLAB's own.  Octave's randn is a different algorithm, so there the same
% Mersenne Twister state (mt19937_seed123_state.txt: 624 words, then a position line) is loaded into
% zig_randn_from_state.m, which rebuilds MATLAB's ziggurat transform.

if exist('OCTAVE_VERSION', 'builtin')
  z = zig_randn_from_state(800, 'mt19937_seed123_state.txt');
else
  rng(123);
  z = randn(800, 1);
end
printf('first draws: %.4f %.4f %.4f %.4f  (rng(123); randn in MATLAB R2026b: 0.7643 -0.6050 -1.0350 0.2014)\n', z(1:4));

tol_pt = 0.005;
% figure, first draw of x, first draw of y (1-based), mean x, sd x, mean y, sd y, points drawn
recipe = {'Figure 7',   1, 151, 2.5, 0.4, 75, 2, 150;
          'Figure 7', 301, 351, 2.5, 1.8, 75, 7,  50;
          'Figure 6', 401, 601, 2.5, 0.8, 75, 3, 200};

fid = fopen('ACS-Omega-2026-PMC13103779-10.1021--acsomega.5c12043-pareto-front-plots.csv');
d = textscan(fid, '%s %s %f %f %f %f %f %f', 'Delimiter', ',', 'HeaderLines', 1);
fclose(fid);
fid = fopen('axes.csv');
a = textscan(fid, '%s %s %f %f', 'Delimiter', ',', 'HeaderLines', 1);
fclose(fid);

total = 0; matched = 0; worst = 0;
figs = {'Figure 7', 'Figure 6'};
for f = 1:2
  fig = figs{f};
  sx = polyfit(a{3}(strcmp(a{1}, fig) & strcmp(a{2}, 'x')), a{4}(strcmp(a{1}, fig) & strcmp(a{2}, 'x')), 1);
  sy = polyfit(a{3}(strcmp(a{1}, fig) & strcmp(a{2}, 'y')), a{4}(strcmp(a{1}, fig) & strcmp(a{2}, 'y')), 1);
  tolx = tol_pt * abs(sx(1)); toly = tol_pt * abs(sy(1));
  px = d{7}(strcmp(d{1}, fig)); py = d{8}(strcmp(d{1}, fig));   % published x and y, in drawing order
  gx = []; gy = [];
  for r = 1:size(recipe, 1)
    if ~strcmp(recipe{r, 1}, fig), continue; end
    n = recipe{r, 8};
    x = recipe{r, 4} + recipe{r, 5} * z(recipe{r, 2} + (0:n-1));
    y = recipe{r, 6} + recipe{r, 7} * z(recipe{r, 3} + (0:n-1));
    keep = x >= 0.5 & x <= 4.5;
    gx = [gx; x(keep)]; gy = [gy; y(keep)];
  end
  if numel(gx) ~= numel(px), error('%s: %d generated points, %d dots', fig, numel(gx), numel(px)); end
  ok = abs(px - gx) <= tolx & abs(py - gy) <= toly;
  worst = max([worst; abs(px - gx) / abs(sx(1)); abs(py - gy) / abs(sy(1))]);
  printf('%s: %d of %d dots within %.3f pt of a generated point\n', fig, sum(ok), numel(px), tol_pt);
  total = total + numel(px); matched = matched + sum(ok);
end
printf('largest |published - generated|: %.4f pt\n', worst);
printf('%d of %d plotted dots of Figures 6 and 7 within %.3f pt of MATLAB rng(123) randn() draws\n', matched, total, tol_pt);
if matched ~= total, exit(1); end
