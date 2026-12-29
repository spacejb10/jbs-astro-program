The C sources of SEP 1.4.1 (https://github.com/sep-developers/sep), the star finder taken from Emmanuel Bertin's
SExtractor. Licence: LGPL 3 (LGPL_LICENSE.txt), some files also BSD or MIT; see the start of each file.

Three changes. In convolve.c the inner loop of matched_filter() is written so that the compiler can work on several pixels
at once. The sums and their order are the same, and so are the results.
In deblend.c the random numbers that share out the faint edges of touching stars start afresh for every image.
In extract.c (and extract.h) the list of all stars grows in large steps instead of by one star at a time.
