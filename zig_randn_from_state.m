function z = zig_randn_from_state(n, state_file)
% MATLAB's randn (Marsaglia-Tsang ziggurat, 256 layers, on the Mersenne Twister) rebuilt from the
% Mersenne Twister state of rng(123) stored in state_file (624 words, then a position line).
% Only used under GNU Octave, whose own randn is a different algorithm; MATLAB calls its own randn.
  st = load(state_file);
  mt = uint64(st(1:624));
  nwords = ceil(2.4 * n) + 400;
  words = mt_words(mt, nwords);
  R = 3.6541528853610088;
  M = 2^52;
  v = R * exp(-R^2 / 2) + sqrt(pi / 2) * erfc(R / sqrt(2));
  w = zeros(1, 256); k = zeros(1, 256); f = zeros(1, 256);
  x1 = R;
  w(256) = x1 / M; f(256) = exp(-0.5 * x1 * x1);
  k(1) = floor(x1 * f(256) / v * M); w(1) = v / f(256) / M; f(1) = 1;
  for i = 255:-1:2                     % layer i-1 in the 0-based numbering of the Python replay
    x = sqrt(-2 * log(v / x1 + f(i + 1)));
    k(i + 1) = floor(x / x1 * M); w(i) = x / M; f(i) = exp(-0.5 * x * x);
    x1 = x;
  end
  k(2) = 0;
  pos = 0;
  z = zeros(n, 1);
  for j = 1:n
    while true
      a = double(words(pos + 1)); b = double(words(pos + 2)); pos = pos + 2;
      layer = mod(floor(b / 2^24) + 1, 256) + 1;               % 1-based
      q = (floor(a / 8) * 2^24 + mod(b, 2^24)) - 2^52;
      x = q * w(layer);
      if abs(q) < k(layer), break; end
      if layer == 1                                             % tail
        while true
          [u1, pos] = u53(words, pos); [u2, pos] = u53(words, pos);
          xx = -log(u1) / R; yy = -log(u2);
          if yy + yy >= xx * xx, break; end
        end
        if q > 0, x = R + xx; else, x = -(R + xx); end
        break
      end
      [u, pos] = u53(words, pos);
      if f(layer) + u * (f(layer - 1) - f(layer)) < exp(-0.5 * x * x), break; end
    end
    z(j) = x;
  end
end

function [u, pos] = u53(words, pos)
  a = floor(double(words(pos + 1)) / 32); b = floor(double(words(pos + 2)) / 64); pos = pos + 2;
  u = (a * 67108864 + b) / 9007199254740992;
end

function out = mt_words(mt, nwords)
% tempered 32-bit outputs of MT19937 starting from the state mt (uint64 holding 32-bit words)
  N = 624; Mo = 397; MASK = uint64(4294967295);
  out = zeros(nwords, 1);
  got = 0;
  while got < nwords
    for i = 1:N
      i1 = mod(i, N) + 1; im = mod(i + Mo - 1, N) + 1;
      y = bitor(bitand(mt(i), uint64(2147483648)), bitand(mt(i1), uint64(2147483647)));
      nxt = bitxor(mt(im), bitshift(y, -1));
      if bitand(y, uint64(1)), nxt = bitxor(nxt, uint64(2567483615)); end
      mt(i) = nxt;
    end
    for i = 1:N
      y = mt(i);
      y = bitxor(y, bitshift(y, -11));
      y = bitxor(y, bitand(bitand(bitshift(y, 7), MASK), uint64(2636928640)));
      y = bitxor(y, bitand(bitand(bitshift(y, 15), MASK), uint64(4022730752)));
      y = bitxor(y, bitshift(y, -18));
      got = got + 1;
      if got > nwords, break; end
      out(got) = double(y);
    end
  end
end
