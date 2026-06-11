function [x,S_tdr,f,Sf] = snp2tdr(fileName,f_min,f_max,f_max_I,t_os)

pkg load signal
pkg load miscellaneous

[S,Zc,f] = read_snp(fileName);

filterData = load('chirp_filt_100_2500.mat');
H = filterData.H_chirp_filt(2:end)(:);

binGood_f = (f <= f_max);
S = S(:,:,binGood_f);
Sf = S(2,1,:)(:);
H = H(binGood_f);
f = f(binGood_f);
S(:,:,f < f_min) = 0;
S21 = S(2,1,:)(:);
S21 = S21.*H.*conj(H);
df = f(2) - f(1);

f_pad = (0:df:f_max_I)(:);
e_os = exp(-1i*2*pi*f_pad*t_os);
%S21_pad = [0 ; S21 ; zeros([(numel(f_pad) - 1 - numel(S21)) 1])];
S21_pad = [S21(1) ; S21 ; zeros([(numel(f_pad) - 1 - numel(S21)) 1])];
S21_pad = S21_pad.*e_os;
S21_pad = [flipud(conj(S21_pad(2:end))) ; S21_pad];
%S21_pad = [flipud(S21_pad(2:end)) ; conj(S21_pad)];





S21_tdr = ifft(S21_pad)*sqrt(numel(S21_pad)/(2*pi));
%S21_tdr = fft(S21_pad);
S21_env = abs(hilbert(real(S21_tdr)));


fs = f_pad(end)*2;
dt = 1/fs;

t = ((1:numel(S21_tdr)) - 1).'*dt;
c0 = physical_constant('speed of light in vacuum');

x = t*c0;

S_tdr = S21_env;

end
