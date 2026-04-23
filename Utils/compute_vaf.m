function vaf = compute_vaf(x, xhat)
%computes the VAF between original and reconstructed signal
%:param x: original signal
%:param x_rec: reconstructed signal
%:return: VAF
x = x - mean(x, 1);
xhat = xhat - mean(xhat, 1);
vaf = 1 - (sum(sum(power(x - xhat, 2)))) / (sum(sum(power(x, 2))));
end